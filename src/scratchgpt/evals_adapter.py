"""Adapter for the portfolio evaluation harness (`agent-eval-harness`).

The harness is an optional sibling dependency. Everything that does the work
(running the model, grading a call) is plain code that the unit tests exercise
without it; only the thin `Agent` wrapper and the check function touch harness
types, and they fail with a clear message when the harness is not installed.

Usage:

    evals run --suite evals/suites/toolcall \\
        --agent scratchgpt.evals_adapter:make_agent \\
        --agent-arg checkpoint=runs/toolcall/full.pt \\
        --agent-arg tokenizer=runs/tokenizer.json
"""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scratchgpt.constrain.schema import json_equal
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall.engine import CallOutput, ToolCaller
from scratchgpt.toolcall.format import ToolSpec, serialize_call
from scratchgpt.toolcall.synth import TOOL_UNIVERSE
from scratchgpt.train.checkpoint import load_model

try:
    from agent_evals import Event, GradeResult, PreparedTask, Trajectory, Usage

    HARNESS_AVAILABLE = True
except ImportError:
    HARNESS_AVAILABLE = False

MODEL_NAME = "scratchgpt-toolcall"


@dataclass(frozen=True)
class StepRecord:
    """One single-step run, in plain types."""

    output: CallOutput
    started_at: float
    latency_ms: float


def resolve_tools(names: list[str] | None) -> list[ToolSpec]:
    """Map the tool names in a task's metadata to specifications from the universe."""
    if not names:
        return list(TOOL_UNIVERSE)
    known = {spec.name: spec for spec in TOOL_UNIVERSE}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"task refers to unknown tools: {', '.join(unknown)}")
    return [known[name] for name in names]


def run_step(
    caller: ToolCaller,
    instruction: str,
    tools: list[ToolSpec],
    constrained: bool,
    clock: Callable[[], float] = time.time,
    timer: Callable[[], float] = time.perf_counter,
) -> StepRecord:
    started_at, started = clock(), timer()
    output = caller.call(tools, instruction, constrained=constrained)
    return StepRecord(output, started_at, (timer() - started) * 1000.0)


def grade_call(
    expected: dict[str, Any], tool: str | None, arguments: dict[str, Any] | None
) -> tuple[bool, dict[str, float]]:
    """Exact match on the call, plus the three tool-calling rates as metrics."""
    valid = tool is not None and arguments is not None
    correct_tool = valid and tool == expected.get("name")
    correct_arguments = correct_tool and json_equal(arguments, expected.get("arguments", {}))
    metrics = {
        "valid_json": float(valid),
        "correct_tool": float(correct_tool),
        "correct_arguments": float(correct_arguments),
    }
    return bool(correct_arguments), metrics


def _require_harness() -> None:
    if not HARNESS_AVAILABLE:
        raise RuntimeError(
            "agent-eval-harness is not installed; run `uv sync --extra evals` next to the "
            "sibling repository"
        )


class ScratchToolAgent:
    """`agent_evals.Agent`: one constrained (or free) tool call per task."""

    def __init__(self, caller: ToolCaller, constrained: bool = True, name: str | None = None):
        _require_harness()
        self.caller = caller
        self.constrained = constrained
        self.name = name or (
            "scratchgpt-constrained" if constrained else "scratchgpt-unconstrained"
        )

    async def run(self, task: "PreparedTask") -> "Trajectory":
        tools = resolve_tools(task.spec.metadata.get("tools"))
        record = await asyncio.to_thread(
            run_step, self.caller, task.spec.instruction, tools, self.constrained
        )
        output = record.output
        usage = Usage(
            input_tokens=output.prompt_tokens, output_tokens=output.completion_tokens, cost_usd=0.0
        )
        events = [
            Event(
                kind="model_call",
                step=0,
                started_at=record.started_at,
                latency_ms=record.latency_ms,
                model=MODEL_NAME,
                usage=usage,
            )
        ]
        call = output.parsed.call
        if call is not None:
            events.append(
                Event(
                    kind="tool_call",
                    step=0,
                    started_at=record.started_at,
                    tool=call.name,
                    arguments=call.arguments,
                    result="",
                )
            )
            final_output = serialize_call(call)
        else:
            events.append(
                Event(
                    kind="error",
                    step=0,
                    started_at=record.started_at,
                    role="assistant",
                    content=f"unparseable tool call: {output.parsed.error}",
                )
            )
            final_output = output.text
        return Trajectory(
            task_id=task.spec.id,
            agent=self.name,
            model=MODEL_NAME,
            events=events,
            final_output=final_output,
            stop_reason="completed",
            usage=usage,
            metadata={"constrained": self.constrained, "raw_output": output.text},
        )


def make_agent(
    checkpoint: str = "runs/toolcall/full.pt",
    tokenizer: str = "runs/tokenizer.json",
    constrained: bool = True,
    name: str | None = None,
) -> ScratchToolAgent:
    """Agent factory for `evals run --agent scratchgpt.evals_adapter:make_agent`."""
    _require_harness()
    for path in (checkpoint, tokenizer):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found; run `make results` to train the model")
    caller = ToolCaller(load_model(Path(checkpoint), "cpu"), BPETokenizer.load(Path(tokenizer)))
    return ScratchToolAgent(caller, constrained=constrained, name=name)


def check_tool_call(
    task: "PreparedTask", trajectory: "Trajectory", config: dict[str, Any]
) -> "GradeResult":
    """Programmatic check: the trajectory's tool call equals `config.expected` exactly."""
    _require_harness()
    call = next((event for event in trajectory.events if event.kind == "tool_call"), None)
    tool = None if call is None else call.tool
    arguments = None if call is None else call.arguments
    passed, metrics = grade_call(config["expected"], tool, arguments)
    return GradeResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        metrics=metrics,
        details={"expected": config["expected"], "got": trajectory.final_output},
    )
