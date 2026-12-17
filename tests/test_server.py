"""The OpenAI-compatible endpoint, driven by an HTTP client."""

import json
from itertools import count
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from scratchgpt.model import GPT
from scratchgpt.serve import create_app
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall import TOOL_UNIVERSE, ToolCaller, parse_call

TOOLS = [{"type": "function", "function": spec.model_dump()} for spec in TOOL_UNIVERSE[:4]]
USER = {"role": "user", "content": "What is the weather in Paris in celsius?"}


@pytest.fixture
def client(tiny_model: GPT, tokenizer: BPETokenizer) -> TestClient:
    counter = count(1)
    app = create_app(ToolCaller(tiny_model, tokenizer), "scratchgpt-test", clock=lambda: 1700000000.0,
                     id_factory=lambda: f"{next(counter):04d}")  # fmt: skip
    return TestClient(app)


def _post(client: httpx.Client, **body: Any) -> httpx.Response:
    return client.post("/v1/chat/completions", json={"model": "scratchgpt-test", **body})


def test_health_and_models(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    models = client.get("/v1/models").json()
    assert models["object"] == "list" and models["data"][0]["id"] == "scratchgpt-test"


def test_tools_in_tool_calls_out(client: TestClient) -> None:
    response = _post(client, messages=[{"role": "system", "content": "be brief"}, USER],
                     tools=TOOLS, max_tokens=256)  # fmt: skip
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion" and body["created"] == 1700000000
    assert body["id"].startswith("chatcmpl-")
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["index"] == 0
    message = choice["message"]
    assert message["role"] == "assistant" and message["content"] is None
    (call,) = message["tool_calls"]
    assert call["type"] == "function" and call["id"].startswith("call_")
    arguments = json.loads(call["function"]["arguments"])
    wire = json.dumps({"name": call["function"]["name"], "arguments": arguments})
    assert parse_call(wire, list(TOOL_UNIVERSE[:4])).schema_valid
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["completion_tokens"] > 0


def test_same_request_same_answer(client: TestClient) -> None:
    first = _post(client, messages=[USER], tools=TOOLS).json()["choices"][0]["message"]
    second = _post(client, messages=[USER], tools=TOOLS).json()["choices"][0]["message"]
    assert first["tool_calls"][0]["function"] == second["tool_calls"][0]["function"]
    sampled = [
        _post(client, messages=[USER], tools=TOOLS, temperature=1.0, seed=5).json()["choices"][0][
            "message"
        ]["tool_calls"][0]["function"]
        for _ in range(2)
    ]
    assert sampled[0] == sampled[1]


def test_named_tool_choice_restricts_the_call(client: TestClient) -> None:
    choice = {"type": "function", "function": {"name": "set_timer"}}
    body = _post(client, messages=[USER], tools=TOOLS, tool_choice=choice).json()
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "set_timer"
    missing = {"type": "function", "function": {"name": "nope"}}
    error = _post(client, messages=[USER], tools=TOOLS, tool_choice=missing)
    assert error.status_code == 400 and error.json()["error"]["param"] == "tool_choice"


def test_follow_up_after_a_tool_result_is_text(client: TestClient) -> None:
    first = _post(client, messages=[USER], tools=TOOLS).json()["choices"][0]["message"]
    messages = [
        USER,
        {"role": "assistant", "content": None, "tool_calls": first["tool_calls"]},
        {"role": "tool", "tool_call_id": first["tool_calls"][0]["id"],
         "content": '{"status":"ok"}'},
    ]  # fmt: skip
    body = _post(client, messages=messages, tools=TOOLS).json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert isinstance(choice["message"]["content"], str)
    assert choice["message"].get("tool_calls") is None
    orphan = _post(client, messages=[USER, {"role": "tool", "tool_call_id": "x", "content": "y"}])
    assert orphan.status_code == 400


def test_plain_completion_without_tools(client: TestClient) -> None:
    body = _post(client, messages=[{"role": "user", "content": "The little robot"}],
                 max_tokens=5).json()  # fmt: skip
    choice = body["choices"][0]
    assert choice["finish_reason"] in ("stop", "length")
    assert isinstance(choice["message"]["content"], str)
    assert body["usage"]["completion_tokens"] <= 5
    none = _post(client, messages=[USER], tools=TOOLS, tool_choice="none", max_tokens=4).json()
    assert none["choices"][0]["message"].get("tool_calls") is None


def test_content_parts_are_flattened(client: TestClient) -> None:
    parts = [{"type": "text", "text": "What is the weather "}, {"type": "text", "text": "in Oslo?"}]
    body = _post(client, messages=[{"role": "user", "content": parts}], tools=TOOLS).json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"


def test_streaming_emits_sse_chunks(client: TestClient) -> None:
    with client.stream("POST", "/v1/chat/completions",
                       json={"messages": [USER], "tools": TOOLS, "stream": True}) as response:  # fmt: skip
        assert response.headers["content-type"].startswith("text/event-stream")
        events = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    first, final = json.loads(events[0]), json.loads(events[1])
    assert first["object"] == "chat.completion.chunk"
    delta = first["choices"][0]["delta"]
    assert delta["role"] == "assistant" and delta["tool_calls"][0]["index"] == 0
    assert json.loads(delta["tool_calls"][0]["function"]["arguments"]) is not None
    assert final["choices"][0]["finish_reason"] == "tool_calls" and "usage" in final


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ({"messages": []}, "at least 1"),
        ({"messages": [USER], "n": 2}, "n=1"),
        ({"messages": [{"role": "robot", "content": "x"}]}, "Input should be"),
        ({"messages": [USER], "temperature": 9}, "less than or equal"),
        ({"messages": [USER], "tools": [TOOLS[0], TOOLS[0]]}, "unique"),
        ({}, "required"),
    ],
)
def test_bad_requests_use_the_openai_error_envelope(
    client: TestClient, body: dict[str, Any], fragment: str
) -> None:
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error" and fragment in error["message"]


def test_unsupported_tool_schema_is_a_400(client: TestClient) -> None:
    tool = {"type": "function", "function": {
        "name": "match", "parameters": {"type": "object", "properties": {
            "expr": {"type": "string", "pattern": "^a+$"}}}}}  # fmt: skip
    response = _post(client, messages=[USER], tools=[tool])
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "unsupported_schema" and "pattern" in error["message"]


def test_tool_without_parameters_gets_an_empty_object(client: TestClient) -> None:
    tool = {"type": "function", "function": {"name": "ping", "description": "Ping."}}
    body = _post(client, messages=[USER], tools=[tool]).json()
    function = body["choices"][0]["message"]["tool_calls"][0]["function"]
    assert function == {"name": "ping", "arguments": "{}"}
