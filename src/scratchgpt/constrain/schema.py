"""Compile a JSON Schema subset into derivative nodes, and validate instances.

The supported subset is stated in `SPEC.md` section 5.3. Anything outside it
raises `UnsupportedSchemaError`: silently ignoring a constraint would break the
guarantee that constrained output validates.

The language generated is narrower than the schema in three deliberate ways:
objects are closed and keyed in declaration order, there is no insignificant
whitespace, and numbers have no exponent. Every generated string is still valid
against the schema as written.
"""

import json
from typing import Any

from scratchgpt.constrain.nodes import (
    EPSILON,
    Digits,
    IntRange,
    Lit,
    Node,
    StringBody,
    alt,
    seq,
)

DEFAULT_MAX_STRING = 64
DEFAULT_MAX_ITEMS = 8
DEFAULT_INT_LIMIT = 10**15 - 1
NUMBER_INT_DIGITS = 15
NUMBER_FRACTION_DIGITS = 6

_ANNOTATIONS = frozenset(
    {"description", "title", "default", "examples", "$schema", "$id", "$comment", "strict"}
)
_COMMON = frozenset({"type", "enum", "const", "anyOf"})
_BY_TYPE: dict[str, frozenset[str]] = {
    "object": frozenset({"properties", "required", "additionalProperties"}),
    "array": frozenset({"items", "minItems", "maxItems"}),
    "string": frozenset({"minLength", "maxLength"}),
    "integer": frozenset({"minimum", "maximum"}),
    "number": frozenset(),
    "boolean": frozenset(),
    "null": frozenset(),
}

_SCALAR_BOUNDS = frozenset({"minLength", "maxLength", "minimum", "maximum"})

Schema = dict[str, Any]


class UnsupportedSchemaError(ValueError):
    """The schema uses a keyword or a shape outside the supported subset."""


def dumps(value: Any) -> str:
    """The compact serialisation that the constrained decoder emits."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def compile_schema(schema: Schema) -> Node:
    """Return the node whose language is the compact JSON documents for `schema`."""
    if not isinstance(schema, dict):
        raise UnsupportedSchemaError("a schema must be a JSON object")
    keys = set(schema) - _ANNOTATIONS
    if "const" in keys:
        _reject_extra(keys - {"const", "type"}, "const")
        _check_literal(schema["const"], schema)
        return Lit(dumps(schema["const"]).encode("utf-8"))
    if "enum" in keys:
        values = schema["enum"]
        if not isinstance(values, list) or not values:
            raise UnsupportedSchemaError("enum must be a non-empty array")
        _reject_extra(keys - {"enum", "type"} - _SCALAR_BOUNDS, "enum")
        rest = {k: v for k, v in schema.items() if k != "enum"}
        for value in values:
            _check_literal(value, rest)
        return alt(*(Lit(dumps(value).encode("utf-8")) for value in values))
    if "anyOf" in keys:
        _reject_extra(keys - {"anyOf"}, "anyOf")
        options = schema["anyOf"]
        if not isinstance(options, list) or not options:
            raise UnsupportedSchemaError("anyOf must be a non-empty array")
        return alt(*(compile_schema(option) for option in options))
    kind = schema.get("type")
    if isinstance(kind, list):
        if not kind:
            raise UnsupportedSchemaError("type must not be an empty array")
        return alt(*(compile_schema({**schema, "type": one}) for one in kind))
    if kind not in _BY_TYPE:
        raise UnsupportedSchemaError(
            f"schema needs a supported type, enum, const or anyOf (got type={kind!r})"
        )
    _reject_extra(keys - _COMMON - _BY_TYPE[kind], kind)
    if kind == "object":
        return _compile_object(schema)
    if kind == "array":
        return _compile_array(schema)
    if kind == "string":
        low, high = _bounds(schema, "minLength", "maxLength", 0, DEFAULT_MAX_STRING)
        return seq(Lit(b'"'), StringBody(low, high))
    if kind == "integer":
        return _compile_integer(schema)
    if kind == "number":
        return _number_node()
    if kind == "boolean":
        return alt(Lit(b"true"), Lit(b"false"))
    return Lit(b"null")


def _reject_extra(extra: set[str], context: str) -> None:
    if extra:
        raise UnsupportedSchemaError(
            f"unsupported keyword(s) for {context}: {', '.join(sorted(extra))}"
        )


def _check_literal(value: Any, schema: Schema) -> None:
    rest = {k: v for k, v in schema.items() if k not in ("const", "enum")}
    if set(rest) - _ANNOTATIONS:
        problems = validate(value, rest)
        if problems:
            raise UnsupportedSchemaError(
                f"literal {value!r} contradicts its own schema: {problems[0]}"
            )


def _bounds(schema: Schema, low_key: str, high_key: str, low: int, high: int) -> tuple[int, int]:
    low_value = schema.get(low_key, low)
    high_value = schema.get(high_key, max(high, low_value) if isinstance(low_value, int) else high)
    for key, value in ((low_key, low_value), (high_key, high_value)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise UnsupportedSchemaError(f"{key} must be a non-negative integer")
    if low_value > high_value:
        raise UnsupportedSchemaError(f"{low_key} is larger than {high_key}")
    return low_value, high_value


def _compile_integer(schema: Schema) -> Node:
    low = schema.get("minimum", -DEFAULT_INT_LIMIT)
    high = schema.get("maximum", DEFAULT_INT_LIMIT)
    for key, value in (("minimum", low), ("maximum", high)):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise UnsupportedSchemaError(f"{key} must be a number")
    low_int = int(-(-low // 1))
    high_int = int(high // 1)
    if "minimum" in schema and "maximum" not in schema:
        high_int = max(high_int, low_int)
    if "maximum" in schema and "minimum" not in schema:
        low_int = min(low_int, high_int)
    if low_int > high_int:
        raise UnsupportedSchemaError("no integer satisfies minimum and maximum")
    return IntRange(low_int, high_int)


def _number_node() -> Node:
    whole = alt(Lit(b"0"), seq(alt(*(Lit(bytes([d])) for d in b"123456789")), Digits(0, 14)))
    fraction = alt(EPSILON, seq(Lit(b"."), Digits(1, NUMBER_FRACTION_DIGITS)))
    return seq(alt(EPSILON, Lit(b"-")), whole, fraction)


def _compile_object(schema: Schema) -> Node:
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        raise UnsupportedSchemaError("properties must be an object and required an array")
    missing = [name for name in required if name not in properties]
    if missing:
        raise UnsupportedSchemaError(f"required names without a schema: {', '.join(missing)}")
    names = list(properties)
    values = [compile_schema(properties[name]) for name in names]
    needed = set(required)
    memo: dict[tuple[int, bool], Node] = {}

    def tail(index: int, first: bool) -> Node:
        """Everything after the members before `index`; `first` means none was emitted."""
        key = (index, first)
        if key not in memo:
            if index == len(names):
                memo[key] = Lit(b"}")
            else:
                prefix = ("" if first else ",") + dumps(names[index]) + ":"
                include = seq(Lit(prefix.encode("utf-8")), values[index], tail(index + 1, False))
                memo[key] = (
                    include if names[index] in needed else alt(include, tail(index + 1, first))
                )
        return memo[key]

    return seq(Lit(b"{"), tail(0, True))


def _compile_array(schema: Schema) -> Node:
    if "items" not in schema:
        raise UnsupportedSchemaError("an array schema must declare items")
    low, high = _bounds(schema, "minItems", "maxItems", 0, DEFAULT_MAX_ITEMS)
    item = compile_schema(schema["items"])

    def more(count: int) -> Node:
        """What may follow once `count` items have been emitted."""
        options: list[Node] = []
        if count >= low:
            options.append(Lit(b"]"))
        if count < high:
            options.append(seq(Lit(b","), item, more(count + 1)))
        return alt(*options)

    first: list[Node] = [Lit(b"]")] if low == 0 else []
    if high > 0:
        first.append(seq(item, more(1)))
    return seq(Lit(b"["), alt(*first))


# --------------------------------------------------------------------- validation


def validate(instance: Any, schema: Schema) -> list[str]:
    """Check an instance against a schema of the supported subset.

    Returns a list of problems (empty when valid). Semantics are those of JSON
    Schema, so an object may carry undeclared keys unless `additionalProperties`
    is false. The test suite cross-checks this function against the `jsonschema`
    package.
    """
    problems: list[str] = []
    _validate(instance, schema, "$", problems)
    return problems


def _is_type(instance: Any, kind: str) -> bool:
    if kind == "object":
        return isinstance(instance, dict)
    if kind == "array":
        return isinstance(instance, list)
    if kind == "string":
        return isinstance(instance, str)
    if kind == "boolean":
        return isinstance(instance, bool)
    if kind == "null":
        return instance is None
    if isinstance(instance, bool) or not isinstance(instance, int | float):
        return False
    return kind == "number" or isinstance(instance, int) or float(instance).is_integer()


def json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right) and (isinstance(left, int | float) == isinstance(right, int | float))


def _validate(instance: Any, schema: Schema, path: str, problems: list[str]) -> None:
    if "const" in schema and not json_equal(instance, schema["const"]):
        problems.append(f"{path}: expected the constant {schema['const']!r}")
    if "enum" in schema and not any(json_equal(instance, v) for v in schema["enum"]):
        problems.append(f"{path}: {instance!r} is not one of the allowed values")
    if "anyOf" in schema and all(validate(instance, option) for option in schema["anyOf"]):
        problems.append(f"{path}: no anyOf alternative matches")
    kind = schema.get("type")
    if kind is None:
        return
    kinds = kind if isinstance(kind, list) else [kind]
    matching = [one for one in kinds if _is_type(instance, one)]
    if not matching:
        problems.append(f"{path}: expected {' or '.join(kinds)}, got {type(instance).__name__}")
        return
    if isinstance(instance, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in instance:
                problems.append(f"{path}: missing required property {name!r}")
        for name, value in instance.items():
            if name in properties:
                _validate(value, properties[name], f"{path}.{name}", problems)
            elif schema.get("additionalProperties") is False:
                problems.append(f"{path}: unexpected property {name!r}")
    elif isinstance(instance, list):
        if len(instance) < schema.get("minItems", 0):
            problems.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            problems.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for index, value in enumerate(instance):
                _validate(value, schema["items"], f"{path}[{index}]", problems)
    elif isinstance(instance, str):
        if len(instance) < schema.get("minLength", 0):
            problems.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            problems.append(f"{path}: longer than {schema['maxLength']} characters")
    elif isinstance(instance, int | float) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            problems.append(f"{path}: below the minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            problems.append(f"{path}: above the maximum {schema['maximum']}")
