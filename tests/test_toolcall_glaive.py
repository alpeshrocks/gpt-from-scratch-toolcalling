"""The public-dataset parser, tested on a synthetic fixture in the dataset's format."""

import json

from scratchgpt.toolcall.glaive import (
    GLAIVE_LICENCE,
    GLAIVE_REPO,
    GLAIVE_REVISION,
    load_glaive,
    parse_call_text,
    parse_row,
    parse_tools,
)

_RATE = {
    "name": "get_exchange_rate",
    "description": "Get the exchange rate between two currencies",
    "parameters": {
        "type": "object",
        "properties": {
            "base_currency": {"type": "string", "description": "The currency to convert from"},
            "target_currency": {"type": "string", "description": "The currency to convert to"},
        },
        "required": ["base_currency", "target_currency"],
    },
}
_PASSWORD = {
    "name": "generate_password",
    "description": "Generate a random password",
    "parameters": {
        "type": "object",
        "properties": {"length": {"type": "integer"}, "include_symbols": {"type": "boolean"}},
        "required": ["length"],
    },
}
HEADER = "SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\n"
SYSTEM_ONE = HEADER + json.dumps(_RATE, indent=4) + "\n"
SYSTEM_TWO = HEADER + json.dumps(_RATE, indent=4) + "\n\n" + json.dumps(_PASSWORD, indent=4) + "\n"

CHAT_CALLS = (
    "USER: What is the rate from USD to EUR?\n\n\n"
    'ASSISTANT: <functioncall> {"name": "get_exchange_rate", "arguments": '
    '\'{"base_currency": "USD", "target_currency": "EUR"}\'} <|endoftext|>\n\n\n'
    'FUNCTION RESPONSE: {"rate": 0.9}\n\n\n'
    "ASSISTANT: The rate is 0.9. <|endoftext|>\n\n\n"
    "USER: Great, now a 12 character password with symbols.\n\n\n"
    'ASSISTANT: <functioncall> {"name": "generate_password", "arguments": '
    '\'{"length": 12, "include_symbols": true}\'} <|endoftext|>\n\n\n'
)
CHAT_REFUSAL = (
    "USER: Can you book a flight for me?\n\n\n"
    "ASSISTANT: I'm sorry, but I can only look up exchange rates. <|endoftext|>\n\n\n"
)
CHAT_BROKEN = (
    "USER: Convert please.\n\n\n"
    'ASSISTANT: <functioncall> {"name": "get_exchange_rate", "arguments": \'{"base_currency": \'} '
    "<|endoftext|>\n\n\n"
    "USER: And the unknown one.\n\n\n"
    'ASSISTANT: <functioncall> {"name": "launch_rocket", "arguments": \'{}\'} <|endoftext|>\n\n\n'
)


def test_constants_identify_the_pinned_dataset() -> None:
    assert GLAIVE_REPO == "glaiveai/glaive-function-calling-v2"
    assert len(GLAIVE_REVISION) == 40
    assert GLAIVE_LICENCE == "Apache-2.0"


def test_tools_are_extracted_from_the_system_text() -> None:
    assert [tool.name for tool in parse_tools(SYSTEM_TWO)] == [
        "get_exchange_rate",
        "generate_password",
    ]
    assert parse_tools(SYSTEM_ONE)[0].parameters["required"] == [
        "base_currency",
        "target_currency",
    ]
    assert parse_tools("SYSTEM: You are a helpful assistant, with no functions.") == []
    assert parse_tools("SYSTEM: broken { not json } here") == []


def test_calls_with_single_quoted_arguments_are_parsed() -> None:
    call = parse_call_text('<functioncall> {"name": "f", "arguments": \'{"x": "it\'s"}\'} ')
    assert call is not None and call.arguments == {"x": "it's"}
    nested = parse_call_text('<functioncall> {"name": "f", "arguments": {"x": 1}}')
    assert nested is not None and nested.arguments == {"x": 1}
    stringified = parse_call_text('<functioncall> {"name": "f", "arguments": "{\\"x\\": 2}"}')
    assert stringified is not None and stringified.arguments == {"x": 2}
    assert parse_call_text('<functioncall> {"name": "f", "arguments": \'[1]\'}') is None
    assert parse_call_text("<functioncall> gibberish") is None
    assert parse_call_text('<functioncall> {"name": "f", "arguments": "not json"}') is None


def test_row_becomes_one_example_per_call() -> None:
    parsed = parse_row(SYSTEM_TWO, CHAT_CALLS)
    assert parsed.skipped_calls == 0
    first, second = parsed.examples
    assert first.request == "What is the rate from USD to EUR?"
    assert first.call.name == "get_exchange_rate"
    assert first.call.arguments == {"base_currency": "USD", "target_currency": "EUR"}
    assert first.result == '{"rate": 0.9}' and first.answer == "The rate is 0.9."
    assert second.request == "Great, now a 12 character password with symbols."
    assert second.call.arguments == {"length": 12, "include_symbols": True}
    assert second.result is None and second.answer is None
    assert [tool.name for tool in second.tools] == ["get_exchange_rate", "generate_password"]


def test_rows_without_calls_and_broken_calls() -> None:
    assert parse_row(SYSTEM_ONE, CHAT_REFUSAL).examples == []
    broken = parse_row(SYSTEM_ONE, CHAT_BROKEN)
    assert broken.examples == [] and broken.skipped_calls == 2


def test_loader_streams_until_the_limit() -> None:
    rows = [
        {"system": SYSTEM_ONE, "chat": CHAT_REFUSAL},
        {"system": SYSTEM_ONE, "chat": CHAT_BROKEN},
        {"system": SYSTEM_TWO, "chat": CHAT_CALLS},
        {"system": SYSTEM_TWO, "chat": CHAT_CALLS},
    ]
    consumed: list[int] = []

    def stream() -> list[dict[str, object]]:
        for index, row in enumerate(rows):
            consumed.append(index)
            yield row  # type: ignore[misc]

    examples, skipped = load_glaive(3, stream)  # type: ignore[arg-type]
    assert len(examples) == 3 and skipped == 2
    assert consumed == [0, 1, 2, 3]
    few, _ = load_glaive(1, lambda: rows)
    assert len(few) == 1
