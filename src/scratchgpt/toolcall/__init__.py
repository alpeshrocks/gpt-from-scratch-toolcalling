"""Tool calling: strict format, synthetic data, public-dataset loader, engine, metrics."""

from scratchgpt.toolcall.engine import CallOutput, TextOutput, ToolCaller
from scratchgpt.toolcall.format import (
    Example,
    ParsedCall,
    ToolCall,
    ToolSpec,
    parse_call,
    serialize_call,
    tool_call_schema,
)
from scratchgpt.toolcall.metrics import ToolMetrics, evaluate_tool_calling, score_output
from scratchgpt.toolcall.prompt import answer_prompt_ids, call_prompt_ids, encode_example
from scratchgpt.toolcall.synth import TOOL_UNIVERSE, generate_examples, generate_split

__all__ = [
    "TOOL_UNIVERSE",
    "CallOutput",
    "Example",
    "ParsedCall",
    "TextOutput",
    "ToolCall",
    "ToolCaller",
    "ToolMetrics",
    "ToolSpec",
    "answer_prompt_ids",
    "call_prompt_ids",
    "encode_example",
    "evaluate_tool_calling",
    "generate_examples",
    "generate_split",
    "parse_call",
    "score_output",
    "serialize_call",
    "tool_call_schema",
]
