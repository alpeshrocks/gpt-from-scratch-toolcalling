import json
from typing import Any

import jsonschema
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scratchgpt.constrain import (
    Automaton,
    UnsupportedSchemaError,
    compile_schema,
    dumps,
    validate,
)
from scratchgpt.constrain.nodes import EPSILON, IntRange, Lit, StringBody, alt, seq


def accepts(schema: dict[str, Any], text: str) -> bool:
    automaton = Automaton()
    return automaton.matches(automaton.state_for(compile_schema(schema)), text.encode("utf-8"))


WEATHER = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "maxLength": 10},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "days": {"type": "integer", "minimum": 1, "maximum": 14},
        "detailed": {"type": "boolean"},
    },
    "required": ["city", "unit"],
}


@pytest.mark.parametrize(
    "text",
    [
        '{"city":"Paris","unit":"celsius"}',
        '{"city":"","unit":"fahrenheit","days":14}',
        '{"city":"Oslo","unit":"celsius","detailed":false}',
        '{"city":"São Paulo","unit":"celsius","days":1,"detailed":true}',
        '{"city":"a\\"b\\\\c","unit":"celsius"}',
    ],
)
def test_object_accepts_valid_documents(text: str) -> None:
    assert accepts(WEATHER, text)
    assert validate(json.loads(text), WEATHER) == []


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{}",
        '{"city":"Paris"}',
        '{"unit":"celsius","city":"Paris"}',
        '{"city":"Paris","unit":"kelvin"}',
        '{"city":"Paris","unit":"celsius","days":0}',
        '{"city":"Paris","unit":"celsius","days":15}',
        '{"city":"Paris","unit":"celsius","days":07}',
        '{"city":"Paris","unit":"celsius","extra":1}',
        '{"city":"Paris", "unit":"celsius"}',
        '{"city":"Paris","unit":"celsius"} ',
        '{"city":"Paris","unit":"celsius",}',
        '{"city":"elevenchars","unit":"celsius"}',
        '{"city":"line\nbreak","unit":"celsius"}',
        '{"city":"Paris","unit":"celsius","detailed":"yes"}',
    ],
)
def test_object_rejects_invalid_documents(text: str) -> None:
    assert not accepts(WEATHER, text)


def test_all_optional_object_handles_commas() -> None:
    schema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "null"}, "c": {"type": "boolean"}},
    }
    for text in ("{}", '{"a":1}', '{"b":null}', '{"c":true}', '{"a":-5,"c":false}',
                 '{"a":0,"b":null,"c":true}'):  # fmt: skip
        assert accepts(schema, text), text
    for text in ('{,"b":null}', '{"a":1,}', '{"b":null,"a":1}', '{"a":1"b":null}'):
        assert not accepts(schema, text), text


@pytest.mark.parametrize(
    ("low", "high"),
    [(0, 0), (0, 9), (1, 14), (5, 100), (-7, 3), (-120, -15), (98, 1002), (-1, 1), (10, 10)],
)
def test_integer_range_is_exact(low: int, high: int) -> None:
    schema = {"type": "integer", "minimum": low, "maximum": high}
    for value in range(low - 130, high + 130):
        assert accepts(schema, str(value)) == (low <= value <= high), value
    for text in ("", "-", "+1", "01", "-0", "1.0", "1e3", " 1"):
        assert not accepts(schema, text), text


def test_integer_min_len_is_the_shortest_completion() -> None:
    assert IntRange(5, 100).min_len() == 1
    assert IntRange(10, 100).min_len() == 2
    assert IntRange(-120, -15).min_len() == 3
    assert IntRange(100, 999, "1").min_len() == 2
    assert IntRange(0, 50, "5").min_len() == 0
    assert IntRange(60, 500, "5").min_len() == 2


def test_unbounded_integer_and_number() -> None:
    assert accepts({"type": "integer"}, "-999999999999999")
    assert not accepts({"type": "integer"}, "1000000000000000")
    for text in ("0", "-0", "12", "0.5", "-3.250000", "123456789012345.1"):
        assert accepts({"type": "number"}, text), text
        json.loads(text)
    for text in ("", ".5", "1.", "01", "1e5", "--1", "1.0000001", "+1"):
        assert not accepts({"type": "number"}, text), text


def test_string_handles_utf8_and_length_in_characters() -> None:
    schema = {"type": "string", "minLength": 2, "maxLength": 3}
    for value in (
        "ab",
        "abc",
        "éé",
        "日本語",
        "🙂🙂🙂",
        'a"b',
        "a\\b",
        "a\tb",
        "\x00\x1f",
        "\x7f\x7f",
    ):
        assert accepts(schema, dumps(value)), value
    for value in ("", "a", "abcd", "🙂🙂🙂🙂"):
        assert not accepts(schema, dumps(value)), value
    automaton = Automaton()
    start = automaton.state_for(compile_schema(schema))
    for raw in (b'"\xc3"', b'"\xc0\x80x"', b'"\xed\xa0\x80x"', b'"\xf4\x90\x80\x80x"', b'"a\x01"',
                b'"a\\x"', b'"ab', b'"a\\u0041"', b'"a\\u002f"', b'"a\\u00"'):  # fmt: skip
        assert not automaton.matches(start, raw), raw
    for raw in (b'"a\\u001F"', b'"\\u0000\\u0009"', b'"\\/\\b\\f"'):
        assert automaton.matches(start, raw), raw
        json.loads(raw)


def test_array_bounds() -> None:
    schema = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 9},
              "minItems": 1, "maxItems": 3}  # fmt: skip
    for text in ("[1]", "[1,2]", "[1,2,3]"):
        assert accepts(schema, text)
    for text in ("[]", "[1,2,3,4]", "[1,]", "[,1]", "[10]", "[1, 2]"):
        assert not accepts(schema, text)
    assert accepts({"type": "array", "items": {"type": "boolean"}}, "[]")
    assert accepts({"type": "array", "items": {"type": "boolean"}, "maxItems": 0}, "[]")
    assert not accepts({"type": "array", "items": {"type": "boolean"}, "maxItems": 0}, "[true]")


def test_enum_const_anyof_and_type_lists() -> None:
    assert accepts({"enum": ["a", 1, None, True, 2.5]}, "null")
    assert accepts({"enum": ["a", 1, None, True, 2.5]}, '"a"')
    assert not accepts({"enum": ["a", 1]}, '"b"')
    assert accepts({"const": {"k": [1, 2]}}, '{"k":[1,2]}')
    union = {"anyOf": [{"type": "integer", "minimum": 0, "maximum": 5}, {"type": "null"}]}
    assert accepts(union, "3") and accepts(union, "null") and not accepts(union, "6")
    assert accepts({"type": ["string", "null"]}, "null")
    assert accepts({"type": ["string", "null"]}, '"x"')


def test_nested_structures() -> None:
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "integer", "minimum": 0, "maximum": 99}},
                    "required": ["id"],
                },
            }
        },
        "required": ["items"],
    }
    assert accepts(schema, '{"items":[{"id":1},{"id":22}]}')
    assert not accepts(schema, '{"items":[{"id":1},{"id":22},{"id":3}]}')


@pytest.mark.parametrize(
    "schema",
    [
        {},
        {"type": "string", "pattern": "^a"},
        {"type": "string", "format": "date"},
        {"type": "integer", "multipleOf": 2},
        {"type": "integer", "exclusiveMinimum": 0},
        {"type": "number", "minimum": 0},
        {"type": "object", "properties": {"a": {}}},
        {"type": "object", "patternProperties": {}},
        {"type": "object", "properties": {}, "required": ["ghost"]},
        {"type": "array"},
        {"type": "array", "items": {"type": "null"}, "uniqueItems": True},
        {"oneOf": [{"type": "null"}]},
        {"$ref": "#/defs/x"},
        {"type": "tuple"},
        {"type": "string", "minLength": 5, "maxLength": 2},
        {"type": "integer", "minimum": 5, "maximum": 2},
        {"enum": []},
        {"type": "string", "enum": ["ok", 3]},
        {"type": "string", "enum": ["a"], "pattern": "a"},
        {"const": 1, "minimum": 0},
        {"anyOf": []},
    ],
)
def test_unsupported_schemas_are_rejected(schema: dict[str, Any]) -> None:
    with pytest.raises(UnsupportedSchemaError):
        compile_schema(schema)


def test_annotations_and_additional_properties_are_accepted() -> None:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "T",
        "description": "d",
        "type": "object",
        "additionalProperties": False,
        "properties": {"x": {"type": "integer", "description": "an x", "default": 1}},
    }
    assert accepts(schema, '{"x":4}')


def test_node_algebra() -> None:
    assert seq() is EPSILON
    assert seq(Lit(b"a"), Lit(b""), Lit(b"b")) == Lit(b"ab")
    assert alt(Lit(b"a"), Lit(b"a")) == Lit(b"a")
    assert alt(Lit(b"a"), alt(Lit(b"b"), Lit(b"a"))) == alt(Lit(b"b"), Lit(b"a"))
    assert hash(StringBody(0, 3)) == hash(StringBody(0, 3))
    node = seq(alt(EPSILON, Lit(b"-")), Lit(b"1"))
    assert node.min_len() == 1
    assert node.derive(ord("-")) == Lit(b"1")
    assert node.derive(ord("1")) == EPSILON
    assert node.derive(ord("2")) is None
    with pytest.raises(ValueError, match="at least one"):
        alt()


def test_automaton_shares_states_between_schemas() -> None:
    automaton = Automaton()
    one = automaton.state_for(compile_schema({"type": "boolean"}))
    two = automaton.state_for(compile_schema({"anyOf": [{"type": "boolean"}]}))
    assert one == two
    assert automaton.min_remaining(one) == 4
    assert automaton.run(one, b"tru") != -1
    assert automaton.run(one, b"trx") == -1
    assert not automaton.accepting(one)


# --------------------------------------------------------------- property tests

_leaf = st.one_of(
    st.just({"type": "boolean"}),
    st.just({"type": "null"}),
    st.just({"type": "number"}),
    st.builds(
        lambda a, b: {"type": "integer", "minimum": min(a, b), "maximum": max(a, b)},
        st.integers(-2000, 2000),
        st.integers(-2000, 2000),
    ),
    st.builds(
        lambda a, b: {"type": "string", "minLength": min(a, b), "maxLength": max(a, b)},
        st.integers(0, 4),
        st.integers(0, 6),
    ),
    st.builds(
        lambda values: {"enum": values},
        st.lists(
            st.one_of(st.text(max_size=4), st.integers(-9, 9), st.none()), min_size=1, max_size=3
        ),
    ),
)


def _object(children: st.SearchStrategy[dict[str, Any]]) -> st.SearchStrategy[dict[str, Any]]:
    names = st.lists(st.sampled_from(["a", "b", "c", "d é", 'q"']), unique=True, max_size=3)

    def build(keys: list[str], schemas: list[dict[str, Any]], flags: list[bool]) -> dict[str, Any]:
        props = dict(zip(keys, schemas, strict=False))
        required = [k for k, flag in zip(props, flags, strict=False) if flag]
        return {"type": "object", "properties": props, "required": required}

    return st.builds(build, names, st.lists(children, min_size=3, max_size=3),
                     st.lists(st.booleans(), min_size=3, max_size=3))  # fmt: skip


def _array(children: st.SearchStrategy[dict[str, Any]]) -> st.SearchStrategy[dict[str, Any]]:
    return st.builds(
        lambda item, a, b: {"type": "array", "items": item, "minItems": min(a, b),
                            "maxItems": max(a, b)},
        children, st.integers(0, 2), st.integers(0, 3),
    )  # fmt: skip


schemas = st.recursive(
    _leaf,
    lambda children: st.one_of(
        _object(children),
        _array(children),
        st.builds(lambda options: {"anyOf": options}, st.lists(children, min_size=1, max_size=3)),
    ),
    max_leaves=6,
)


def _instances(schema: dict[str, Any]) -> st.SearchStrategy[Any]:
    """Values that satisfy `schema`, for checking that the automaton accepts them."""
    if "enum" in schema:
        return st.sampled_from(schema["enum"])
    if "anyOf" in schema:
        return st.one_of(*(_instances(option) for option in schema["anyOf"]))
    kind = schema["type"]
    if kind == "boolean":
        return st.booleans()
    if kind == "null":
        return st.none()
    if kind == "number":
        return st.one_of(st.integers(-(10**6), 10**6), st.decimals(-999, 999, places=3).map(float))
    if kind == "integer":
        return st.integers(schema["minimum"], schema["maximum"])
    if kind == "string":
        return st.text(min_size=schema["minLength"], max_size=schema["maxLength"])
    if kind == "array":
        return st.lists(_instances(schema["items"]), min_size=schema["minItems"],
                        max_size=schema["maxItems"])  # fmt: skip
    required = set(schema["required"])
    fixed = {k: _instances(v) for k, v in schema["properties"].items() if k in required}
    optional = {k: _instances(v) for k, v in schema["properties"].items() if k not in required}
    return st.fixed_dictionaries(fixed, optional=optional)


def _ordered(value: Any, schema: dict[str, Any]) -> Any:
    """Re-key objects in declaration order, as the constrained language requires."""
    if isinstance(value, dict) and schema.get("type") == "object":
        props = schema["properties"]
        return {k: _ordered(value[k], props[k]) for k in props if k in value}
    if isinstance(value, list) and schema.get("type") == "array":
        return [_ordered(item, schema["items"]) for item in value]
    return value


@settings(max_examples=150, deadline=None)
@given(st.data())
def test_valid_instances_are_accepted(data: st.DataObject) -> None:
    schema = data.draw(schemas)
    if "anyOf" in schema or _contains(schema, "anyOf"):
        return
    instance = data.draw(_instances(schema))
    text = dumps(_ordered(instance, schema))
    if "e" in text.lower() and _contains(schema, "number"):
        return
    assert accepts(schema, text), (schema, text)


def _contains(schema: Any, needle: str) -> bool:
    if isinstance(schema, dict):
        return any(k == needle or v == needle or _contains(v, needle) for k, v in schema.items())
    if isinstance(schema, list):
        return any(_contains(item, needle) for item in schema)
    return False


@settings(max_examples=150, deadline=None)
@given(schemas, st.one_of(st.none(), st.booleans(), st.integers(-3000, 3000), st.text(max_size=5),
                          st.lists(st.integers(-5, 5), max_size=4),
                          st.dictionaries(st.sampled_from(["a", "b", "c"]), st.integers(-5, 5))))  # fmt: skip
def test_validator_agrees_with_jsonschema(schema: dict[str, Any], instance: Any) -> None:
    expected = jsonschema.Draft202012Validator(schema).is_valid(instance)
    assert (validate(instance, schema) == []) == expected, (schema, instance)


@settings(max_examples=100, deadline=None)
@given(schemas, st.text(alphabet='{}[]",:-0123456789.aetrufalsn \\é', max_size=12))
def test_anything_accepted_parses_and_validates(schema: dict[str, Any], text: str) -> None:
    if accepts(schema, text):
        instance = json.loads(text)
        assert validate(instance, schema) == []
        assert jsonschema.Draft202012Validator(schema).is_valid(instance)
