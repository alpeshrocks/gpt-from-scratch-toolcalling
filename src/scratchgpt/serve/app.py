"""An OpenAI-compatible Chat Completions server for the scratch model.

Behaviour, stated plainly because the model is tiny:

- When the request offers tools (and `tool_choice` is not `"none"`), the model
  always answers with exactly one tool call, decoded under the schema constraint.
  It is a single-step tool caller; it never chooses between calling and talking.
- When the last message is a tool result, the model writes a short text reply.
- Without tools it continues the last user message as a plain language model.
"""

import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from scratchgpt.constrain import UnsupportedSchemaError
from scratchgpt.generate import SamplingConfig
from scratchgpt.serve.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ErrorBody,
    ErrorResponse,
    FunctionCallPayload,
    NamedToolChoice,
    ResponseMessage,
    ToolCallPayload,
    UsagePayload,
)
from scratchgpt.toolcall.engine import ToolCaller
from scratchgpt.toolcall.format import ToolCall, ToolSpec

logger = logging.getLogger(__name__)

_EMPTY_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}


class BadRequestError(Exception):
    def __init__(self, message: str, param: str | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.body = ErrorBody(message=message, param=param, code=code)


def _error(status: int, body: ErrorBody) -> JSONResponse:
    return JSONResponse(status_code=status, content=ErrorResponse(error=body).model_dump())


def _tool_specs(request: ChatCompletionRequest) -> list[ToolSpec]:
    specs = [
        ToolSpec(
            name=tool.function.name,
            description=tool.function.description or "",
            parameters=tool.function.parameters or _EMPTY_PARAMETERS,
        )
        for tool in request.tools or []
    ]
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise BadRequestError("tool names must be unique", param="tools")
    if isinstance(request.tool_choice, NamedToolChoice):
        wanted = request.tool_choice.function.name
        specs = [spec for spec in specs if spec.name == wanted]
        if not specs:
            raise BadRequestError(f"tool_choice names an unknown tool: {wanted}", "tool_choice")
    return specs


def _last(messages: list[ChatMessage], role: str) -> ChatMessage | None:
    return next((m for m in reversed(messages) if m.role == role), None)


def _sampling(request: ChatCompletionRequest) -> SamplingConfig:
    # Greedy unless the client asks otherwise: a model this small gains nothing
    # from sampling, and deterministic replies make agent runs reproducible.
    return SamplingConfig(temperature=request.temperature or 0.0, top_p=request.top_p)


def create_app(
    caller: ToolCaller,
    model_name: str = "scratchgpt",
    clock: Callable[[], float] = time.time,
    id_factory: Callable[[], str] = lambda: uuid.uuid4().hex[:24],
) -> FastAPI:
    app = FastAPI(title="scratchgpt", version="0.1.0")
    # The model and the constraint caches are not safe for concurrent use.
    lock = threading.Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        first = error.errors()[0] if error.errors() else {"msg": "invalid request", "loc": ()}
        location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        return _error(400, ErrorBody(message=str(first.get("msg")), param=location or None))

    @app.exception_handler(BadRequestError)
    async def bad_request(_: Request, error: BadRequestError) -> JSONResponse:
        return _error(400, error.body)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "created": 0, "owned_by": "scratchgpt"}],
        }

    def respond(request: ChatCompletionRequest) -> ChatCompletionResponse:
        if request.n != 1:
            raise BadRequestError("only n=1 is supported", param="n")
        tools = _tool_specs(request)
        sampling = _sampling(request)
        last = request.messages[-1]
        user = _last(request.messages, "user")
        user_text = user.text() if user is not None else ""
        limit = request.max_completion_tokens or request.max_tokens
        tool_calls: list[ToolCallPayload] | None = None
        content: str | None = None
        finish: str = "stop"
        with lock:
            if last.role == "tool":
                assistant = _last(request.messages, "assistant")
                if assistant is None or not assistant.tool_calls:
                    raise BadRequestError(
                        "a tool message must follow an assistant message with tool_calls",
                        param="messages",
                    )
                previous = assistant.tool_calls[-1].function
                try:
                    arguments = json.loads(previous.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                reply = caller.answer(
                    tools,
                    user_text,
                    ToolCall(
                        name=previous.name,
                        arguments=arguments if isinstance(arguments, dict) else {},
                    ),
                    last.text(),
                    max_new_tokens=min(limit or 32, 64),
                    sampling=sampling,
                    seed=request.seed,
                )
                content = reply.text
                prompt_tokens, completion_tokens = reply.prompt_tokens, reply.completion_tokens
            elif tools and request.tool_choice != "none":
                try:
                    output = caller.call(tools, user_text, True, sampling, request.seed)
                except UnsupportedSchemaError as error:
                    raise BadRequestError(str(error), "tools", "unsupported_schema") from error
                except ValueError as error:
                    raise BadRequestError(str(error), param="tools") from error
                if output.parsed.call is None:
                    raise RuntimeError(f"constrained output failed to parse: {output.parsed.error}")
                call = output.parsed.call
                tool_calls = [
                    ToolCallPayload(
                        id=f"call_{id_factory()}",
                        function=FunctionCallPayload(
                            name=call.name,
                            arguments=json.dumps(call.arguments, ensure_ascii=False),
                        ),
                    )
                ]
                finish = "tool_calls"
                prompt_tokens, completion_tokens = output.prompt_tokens, output.completion_tokens
            else:
                budget = min(limit or 64, caller.model.config.block_size // 2)
                reply = caller.complete(user_text, budget, sampling, request.seed)
                content = reply.text
                finish = "length" if reply.completion_tokens >= budget else "stop"
                prompt_tokens, completion_tokens = reply.prompt_tokens, reply.completion_tokens
        return ChatCompletionResponse(
            id=f"chatcmpl-{id_factory()}",
            created=int(clock()),
            model=model_name,
            choices=[
                Choice(
                    message=ResponseMessage(content=content, tool_calls=tool_calls),
                    finish_reason=finish,  # type: ignore[arg-type]
                )
            ],
            usage=UsagePayload(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    @app.post("/v1/chat/completions", response_model=None)
    def chat_completions(
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse | StreamingResponse:
        response = respond(request)
        if not request.stream:
            return response
        return StreamingResponse(_sse_chunks(response), media_type="text/event-stream")

    return app


def _sse_chunks(response: ChatCompletionResponse) -> Iterator[str]:
    """The finished reply as Chat Completions stream chunks.

    Generation is short and constrained decoding is not incremental-JSON safe to
    expose mid-token, so the stream carries the complete message in one delta,
    then the finish reason, then the `[DONE]` sentinel.
    """
    choice = response.choices[0]
    base = {
        "id": response.id,
        "object": "chat.completion.chunk",
        "created": response.created,
        "model": response.model,
    }
    delta: dict[str, Any] = {"role": "assistant"}
    if choice.message.content is not None:
        delta["content"] = choice.message.content
    if choice.message.tool_calls:
        delta["tool_calls"] = [
            {"index": index, **call.model_dump()}
            for index, call in enumerate(choice.message.tool_calls)
        ]
    first = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    final = {
        **base,
        "choices": [{"index": 0, "delta": {}, "finish_reason": choice.finish_reason}],
        "usage": response.usage.model_dump(),
    }
    yield f"data: {json.dumps(first)}\n\n"
    yield f"data: {json.dumps(final)}\n\n"
    yield "data: [DONE]\n\n"
