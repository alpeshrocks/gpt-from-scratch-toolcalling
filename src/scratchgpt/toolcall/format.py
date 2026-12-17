"""The strict tool-call format and its data models.

A tool call is one compact JSON object, `{"name": ..., "arguments": {...}}`,
with the argument keys in the order the tool declares them. Parsing never
raises: a model can emit anything, so failures come back as data.
"""

import json
from typing import Any

from pydantic import BaseModel, Field

from scratchgpt.constrain.schema import Schema, dumps, validate


class ToolSpec(BaseModel):
    """A callable tool: a name, a description and a JSON Schema for its arguments."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Example(BaseModel):
    """One supervised example: the offered tools, a request and the gold call."""

    tools: list[ToolSpec]
    request: str
    call: ToolCall
    result: str | None = None
    answer: str | None = None


class ParsedCall(BaseModel):
    """Outcome of parsing model output; `call` is set only when everything checks out."""

    parses: bool = False
    schema_valid: bool = False
    call: ToolCall | None = None
    error: str | None = None


def ordered_arguments(tool: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]:
    """Arguments in the tool's declaration order (undeclared keys keep their order last)."""
    declared = list(tool.parameters.get("properties", {}))
    ordered = {name: arguments[name] for name in declared if name in arguments}
    ordered.update({name: value for name, value in arguments.items() if name not in ordered})
    return ordered


def serialize_call(call: ToolCall, tool: ToolSpec | None = None) -> str:
    """The canonical wire form of a call."""
    arguments = call.arguments if tool is None else ordered_arguments(tool, call.arguments)
    return dumps({"name": call.name, "arguments": arguments})


def tool_call_schema(tools: list[ToolSpec]) -> Schema:
    """A schema that accepts exactly one call to exactly one of `tools`."""
    if not tools:
        raise ValueError("at least one tool is needed to build a tool-call schema")
    names = [tool.name for tool in tools]
    if len(set(names)) != len(names):
        raise ValueError("tool names must be unique")
    return {
        "anyOf": [
            {
                "type": "object",
                "properties": {"name": {"const": tool.name}, "arguments": tool.parameters},
                "required": ["name", "arguments"],
            }
            for tool in tools
        ]
    }


def parse_call(text: str, tools: list[ToolSpec]) -> ParsedCall:
    """Parse model output as a call to one of `tools`."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as error:
        return ParsedCall(error=f"not JSON: {error}")
    if not isinstance(payload, dict):
        return ParsedCall(parses=True, error="the JSON value is not an object")
    name, arguments = payload.get("name"), payload.get("arguments")
    if set(payload) != {"name", "arguments"} or not isinstance(name, str):
        return ParsedCall(parses=True, error="expected exactly the keys name and arguments")
    if not isinstance(arguments, dict):
        return ParsedCall(parses=True, error="arguments is not an object")
    tool = next((candidate for candidate in tools if candidate.name == name), None)
    if tool is None:
        return ParsedCall(parses=True, error=f"unknown tool {name!r}")
    problems = validate(arguments, {**tool.parameters, "additionalProperties": False})
    if problems:
        return ParsedCall(parses=True, error=problems[0])
    return ParsedCall(parses=True, schema_valid=True, call=ToolCall(name=name, arguments=arguments))
