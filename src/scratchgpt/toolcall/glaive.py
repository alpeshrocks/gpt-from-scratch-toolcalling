"""Loader for the public dataset `glaiveai/glaive-function-calling-v2`.

Licence: Apache-2.0 (dataset card on the Hugging Face Hub). Format, verified
against the dataset viewer on 2026-12-16: two string columns. `system` holds a
header sentence followed by zero or more pretty-printed JSON function
definitions. `chat` holds turns introduced by `USER:`, `ASSISTANT:` and
`FUNCTION RESPONSE:`; an assistant turn that calls a function looks like

    <functioncall> {"name": "f", "arguments": '{"x": 1}'} <|endoftext|>

where the arguments are a JSON document wrapped in single quotes, so the whole
object is not itself valid JSON. This module converts each call into an
`Example` in this repository's strict format. The dataset is not downloaded by
any test or by `make results`; the parser is tested on a synthetic fixture.
"""

import json
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

from scratchgpt.toolcall.format import Example, ToolCall, ToolSpec

GLAIVE_REPO = "glaiveai/glaive-function-calling-v2"
GLAIVE_REVISION = "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"
GLAIVE_LICENCE = "Apache-2.0"

_TURN_RE = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):")
_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_ARGUMENTS_RE = re.compile(r'"arguments"\s*:\s*\'(.*)\'\s*\}\s*$', re.DOTALL)
_END = "<|endoftext|>"
_CALL = "<functioncall>"


@dataclass
class GlaiveParse:
    """Examples recovered from one row, plus a count of calls that could not be parsed."""

    examples: list[Example] = field(default_factory=list)
    skipped_calls: int = 0


def parse_tools(system: str) -> list[ToolSpec]:
    """Extract every JSON function definition embedded in the system text."""
    decoder = json.JSONDecoder()
    tools: list[ToolSpec] = []
    position = system.find("{")
    while position != -1:
        try:
            payload, end = decoder.raw_decode(system, position)
        except json.JSONDecodeError:
            position = system.find("{", position + 1)
            continue
        if isinstance(payload, dict) and isinstance(payload.get("name"), str):
            parameters = payload.get("parameters")
            tools.append(
                ToolSpec(
                    name=payload["name"],
                    description=str(payload.get("description", "")),
                    parameters=parameters
                    if isinstance(parameters, dict)
                    else {"type": "object", "properties": {}},
                )
            )
        position = system.find("{", end)
    return tools


def parse_call_text(text: str) -> ToolCall | None:
    """Parse the body of a `<functioncall>` turn, tolerating the single-quoted arguments."""
    body = text.split(_CALL, 1)[1].replace(_END, "").strip()
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("name"), str):
        arguments = payload.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        return (
            ToolCall(name=payload["name"], arguments=arguments)
            if isinstance(arguments, dict)
            else None
        )
    name = _NAME_RE.search(body)
    quoted = _ARGUMENTS_RE.search(body)
    if name is None or quoted is None:
        return None
    try:
        arguments = json.loads(quoted.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(arguments, dict):
        return None
    return ToolCall(name=name.group(1), arguments=arguments)


def _turns(chat: str) -> list[tuple[str, str]]:
    pieces = _TURN_RE.split(chat)
    return [
        (pieces[i], pieces[i + 1].replace(_END, "").strip()) for i in range(1, len(pieces) - 1, 2)
    ]


def parse_row(system: str, chat: str) -> GlaiveParse:
    """Convert one dataset row into examples, one per function call."""
    parsed = GlaiveParse()
    tools = parse_tools(system)
    known = {tool.name for tool in tools}
    turns = _turns(chat)
    request: str | None = None
    for index, (role, text) in enumerate(turns):
        if role == "USER":
            request = text
            continue
        if role != "ASSISTANT" or _CALL not in text:
            continue
        call = parse_call_text(text)
        if call is None or request is None or call.name not in known:
            parsed.skipped_calls += 1
            continue
        result = answer = None
        if index + 2 < len(turns) and turns[index + 1][0] == "FUNCTION RESPONSE":
            follow_role, follow_text = turns[index + 2]
            if follow_role == "ASSISTANT" and _CALL not in follow_text:
                result, answer = turns[index + 1][1], follow_text
        parsed.examples.append(
            Example(tools=tools, request=request, call=call, result=result, answer=answer)
        )
    return parsed


RowStream = Callable[[], Iterable[dict[str, object]]]


def _hub_rows() -> Iterator[dict[str, object]]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "loading the public dataset needs the optional dependency: uv sync --extra data"
        ) from error
    yield from load_dataset(GLAIVE_REPO, split="train", streaming=True, revision=GLAIVE_REVISION)


def load_glaive(limit: int, rows: RowStream | None = None) -> tuple[list[Example], int]:
    """Stream rows until `limit` examples are collected; return them and the skip count."""
    examples: list[Example] = []
    skipped = 0
    for row in (rows or _hub_rows)():
        parsed = parse_row(str(row.get("system", "")), str(row.get("chat", "")))
        skipped += parsed.skipped_calls
        examples.extend(parsed.examples)
        if len(examples) >= limit:
            break
    return examples[:limit], skipped
