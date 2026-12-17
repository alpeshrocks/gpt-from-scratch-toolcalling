"""Tool-calling metrics: valid JSON, correct tool, correct arguments."""

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from scratchgpt.constrain.schema import json_equal
from scratchgpt.toolcall.engine import CallOutput, ToolCaller
from scratchgpt.toolcall.format import Example, serialize_call


@dataclass(frozen=True)
class CallScore:
    parses: bool
    valid: bool
    correct_tool: bool
    correct_arguments: bool


@dataclass(frozen=True)
class ToolMetrics:
    """Rates over all examples: an unparseable output counts as wrong everywhere.

    - `parse_rate`: the output is JSON at all.
    - `valid_json_rate`: it is a call object that validates against an offered tool.
    - `correct_tool_rate`: valid and names the gold tool.
    - `correct_argument_rate`: correct tool and arguments equal to the gold ones,
      which is an exact match on the whole call.
    """

    examples: int
    parse_rate: float
    valid_json_rate: float
    correct_tool_rate: float
    correct_argument_rate: float
    mean_completion_tokens: float
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_output(output: CallOutput, example: Example) -> CallScore:
    call = output.parsed.call
    valid = output.parsed.schema_valid and call is not None
    correct_tool = valid and call is not None and call.name == example.call.name
    correct_arguments = (
        correct_tool and call is not None and json_equal(call.arguments, example.call.arguments)
    )
    return CallScore(output.parsed.parses, valid, correct_tool, correct_arguments)


def aggregate_scores(scores: Sequence[CallScore], tokens: int, seconds: float) -> ToolMetrics:
    count = len(scores)
    if count == 0:
        raise ValueError("no scores to aggregate")
    return ToolMetrics(
        examples=count,
        parse_rate=sum(s.parses for s in scores) / count,
        valid_json_rate=sum(s.valid for s in scores) / count,
        correct_tool_rate=sum(s.correct_tool for s in scores) / count,
        correct_argument_rate=sum(s.correct_arguments for s in scores) / count,
        mean_completion_tokens=tokens / count,
        seconds=seconds,
    )


def evaluate_tool_calling(
    caller: ToolCaller, examples: Sequence[Example], constrained: bool, max_failures: int = 10
) -> tuple[ToolMetrics, list[dict[str, Any]]]:
    """Greedy-decode every example once; return rates and a sample of failures."""
    if not examples:
        raise ValueError("no examples to evaluate")
    started = time.perf_counter()
    scores: list[CallScore] = []
    tokens = 0
    failures: list[dict[str, Any]] = []
    for example in examples:
        output = caller.call(example.tools, example.request, constrained=constrained)
        score = score_output(output, example)
        scores.append(score)
        tokens += output.completion_tokens
        if not score.correct_arguments and len(failures) < max_failures:
            failures.append(
                {
                    "request": example.request,
                    "offered": [tool.name for tool in example.tools],
                    "gold": serialize_call(example.call),
                    "output": output.text,
                    "constrained": constrained,
                    "error": output.parsed.error,
                }
            )
    metrics = aggregate_scores(scores, tokens, time.perf_counter() - started)
    return metrics, failures
