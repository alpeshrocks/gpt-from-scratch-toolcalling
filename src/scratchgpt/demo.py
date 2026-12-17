"""Offline end-to-end demo: the scratch model completes a small agent task.

The model is served behind the OpenAI-compatible endpoint, and a minimal client
loop (the same shape as the sibling coding agent's loop) sends a request with
tools, executes the returned tool call against an in-memory toolbox, sends the
result back and prints the model's reply. No network beyond localhost, no key.
"""

import json
import socket
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import torch
import uvicorn

from scratchgpt.config import ModelConfig, TrainConfig
from scratchgpt.data import ExampleDataset, bundled_stories
from scratchgpt.model import GPT
from scratchgpt.serve import create_app
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall import (
    TOOL_UNIVERSE,
    ToolCaller,
    encode_example,
    generate_examples,
    generate_split,
    serialize_call,
)
from scratchgpt.train import Trainer, load_model, save_model, seed_everything

REQUESTS = (
    "Set a timer for 25 minutes.",
    "Turn off the light in the kitchen.",
    "Read docs/plan.md for me.",
    "Open the file src/main.py.",
)

Emit = Callable[[str], None]


class Toolbox:
    """A tiny in-memory world for the demo tools; every result is a JSON string."""

    def __init__(self) -> None:
        self.files = {"src/main.py": "print('hello')\n", "docs/readme.md": "# Notes\n"}
        self.log: list[tuple[str, dict[str, Any]]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        self.log.append((name, arguments))
        if name == "read_file" and arguments.get("path") not in self.files:
            return json.dumps({"status": "error", "reason": "not found"}, separators=(",", ":"))
        return json.dumps({"status": "ok"}, separators=(",", ":"))


def train_demo_model(out_dir: Path, emit: Emit, steps: int = 700) -> tuple[Path, Path]:
    """Train a small tool-calling model on synthetic data only (about a minute on a CPU)."""
    emit(f"No fine-tuned checkpoint found; training a small demo model for {steps} steps...")
    seed_everything(0)
    texts = list(bundled_stories())
    for example in generate_examples(2000, seed=10_000):
        texts.extend((example.request, serialize_call(example.call)))
        texts.append(" ".join(tool.name for tool in example.tools))
        if example.result and example.answer:
            texts.extend((example.result, example.answer))
    tokenizer = BPETokenizer.train(texts, vocab_size=1024)
    config = ModelConfig(vocab_size=len(tokenizer), block_size=256, n_layer=3, n_head=4, d_model=96)
    model = GPT(config)
    train, _ = generate_split(4000, 50, seed=0)
    data = ExampleDataset(
        [encode_example(tokenizer, example) for example in train],
        config.block_size,
        tokenizer.special_id("<|pad|>"),
    )
    train_config = TrainConfig(
        max_steps=steps,
        batch_size=32,
        learning_rate=3e-3,
        warmup_steps=30,
        eval_interval=0,
        num_threads=4,
    )
    summary = Trainer(model, data, None, train_config).fit()
    emit(
        f"Trained {model.num_parameters():,} parameters in {summary.elapsed_seconds:.0f} s "
        f"(final loss {summary.train_loss:.3f})."
    )
    tokenizer_path, model_path = out_dir / "tokenizer.json", out_dir / "model.pt"
    tokenizer.save(tokenizer_path)
    save_model(model.eval(), model_path, step=steps)
    return model_path, tokenizer_path


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _Server:
    """Run uvicorn in a background thread for the duration of a `with` block."""

    def __init__(self, caller: ToolCaller, model_name: str) -> None:
        self.port = _free_port()
        config = uvicorn.Config(
            create_app(caller, model_name), host="127.0.0.1", port=self.port, log_level="warning"
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> str:
        self._thread.start()
        deadline = time.monotonic() + 15.0
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("the demo server did not start")
            time.sleep(0.05)
        return f"http://127.0.0.1:{self.port}/v1"

    def __exit__(self, *_: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10.0)


def agent_turn(
    client: httpx.Client, base_url: str, model: str, request: str, toolbox: Toolbox, emit: Emit
) -> str:
    """One user request through the loop: call, execute, report back, final reply."""
    tools = [{"type": "function", "function": spec.model_dump()} for spec in TOOL_UNIVERSE]
    messages: list[dict[str, Any]] = [{"role": "user", "content": request}]
    emit(f"\nUSER       {request}")
    first = client.post(
        f"{base_url}/chat/completions", json={"model": model, "messages": messages, "tools": tools}
    )
    first.raise_for_status()
    message = first.json()["choices"][0]["message"]
    call = message["tool_calls"][0]
    arguments = json.loads(call["function"]["arguments"])
    emit(f"MODEL      tool_call {call['function']['name']}({json.dumps(arguments)})")
    result = toolbox.execute(call["function"]["name"], arguments)
    emit(f"TOOL       {result}")
    messages.append({"role": "assistant", "content": None, "tool_calls": message["tool_calls"]})
    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    second = client.post(
        f"{base_url}/chat/completions", json={"model": model, "messages": messages, "tools": tools}
    )
    second.raise_for_status()
    reply = str(second.json()["choices"][0]["message"]["content"])
    emit(f"MODEL      {reply}")
    return reply


def run_demo(runs: Path, emit: Emit) -> None:
    torch.set_num_threads(4)
    model_path, tokenizer_path = runs / "toolcall" / "full.pt", runs / "tokenizer.json"
    if model_path.exists() and tokenizer_path.exists():
        emit(f"Using the fine-tuned model from `make results`: {model_path}")
    else:
        model_path, tokenizer_path = train_demo_model(runs / "demo", emit)
    model = load_model(model_path, "cpu")
    tokenizer = BPETokenizer.load(tokenizer_path)
    caller = ToolCaller(model, tokenizer)
    emit(f"Model: {model.num_parameters():,} parameters, vocabulary {len(tokenizer):,}.")

    emit("\n== 1. Free versus schema-constrained decoding (greedy) ==")
    tools = list(TOOL_UNIVERSE)
    for request in REQUESTS[:2]:
        free = caller.call(tools, request, constrained=False)
        constrained = caller.call(tools, request, constrained=True)
        emit(f"\nrequest       {request}")
        emit(f"unconstrained {free.text}   [schema-valid: {free.parsed.schema_valid}]")
        emit(f"constrained   {constrained.text}   [schema-valid: True by construction]")

    emit("\n== 2. Agent loop over the OpenAI-compatible endpoint ==")
    toolbox = Toolbox()
    with _Server(caller, "scratchgpt") as base_url, httpx.Client(timeout=60.0) as client:
        emit(f"Server listening at {base_url}")
        models = client.get(f"{base_url}/models").json()
        emit(f"GET /v1/models -> {[entry['id'] for entry in models['data']]}")
        for request in REQUESTS:
            agent_turn(client, base_url, "scratchgpt", request, toolbox, emit)
    emit(f"\nTool executions recorded by the toolbox: {len(toolbox.log)}")
    emit("Demo finished.")
