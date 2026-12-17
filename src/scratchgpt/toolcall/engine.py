"""Run the scratch model as a single-step tool caller.

One class is shared by the evaluation code, the HTTP server, the harness
adapter and the demo, so they cannot disagree about prompts or decoding.
"""

from dataclasses import dataclass

import torch

from scratchgpt.constrain import SchemaConstrainer, constrained_generate
from scratchgpt.generate import GREEDY, SamplingConfig, generate
from scratchgpt.model.gpt import GPT
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall.format import ParsedCall, ToolCall, ToolSpec, parse_call, tool_call_schema
from scratchgpt.toolcall.prompt import answer_prompt_ids, call_prompt_ids


@dataclass(frozen=True)
class CallOutput:
    text: str
    parsed: ParsedCall
    prompt_tokens: int
    completion_tokens: int
    constrained: bool


@dataclass(frozen=True)
class TextOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int


class ToolCaller:
    def __init__(self, model: GPT, tokenizer: BPETokenizer, max_call_tokens: int = 96) -> None:
        if len(tokenizer) != model.config.vocab_size:
            raise ValueError("tokenizer and model disagree about the vocabulary size")
        if max_call_tokens >= model.config.block_size:
            raise ValueError("max_call_tokens must leave room for a prompt")
        self.model = model
        self.tokenizer = tokenizer
        self.max_call_tokens = max_call_tokens
        self.constrainer = SchemaConstrainer(tokenizer)
        self._end = tokenizer.special_id("<|end|>")
        self._stops = frozenset({self._end, tokenizer.special_id("<|endoftext|>")})

    @staticmethod
    def _generator(seed: int | None) -> torch.Generator | None:
        return None if seed is None else torch.Generator().manual_seed(seed)

    def call(
        self,
        tools: list[ToolSpec],
        request: str,
        constrained: bool = True,
        sampling: SamplingConfig = GREEDY,
        seed: int | None = None,
    ) -> CallOutput:
        """Ask the model for one tool call.

        With `constrained=True` the output is guaranteed to parse and to validate
        against one of `tools`; a `ValueError` is raised up front if some tool's
        shortest valid call does not fit the token budget.
        """
        budget = self.model.config.block_size - self.max_call_tokens
        prompt = call_prompt_ids(self.tokenizer, tools, request, budget)
        if constrained:
            for tool in tools:
                shortest = self.constrainer.compile(tool_call_schema([tool])).min_tokens
                if shortest > self.max_call_tokens:
                    raise ValueError(
                        f"the shortest valid call to {tool.name!r} needs {shortest} bytes, "
                        f"more than the budget of {self.max_call_tokens} tokens"
                    )
            constraint = self.constrainer.compile(tool_call_schema(tools))
            ids = constrained_generate(
                self.model,
                prompt,
                constraint,
                self.max_call_tokens,
                self._end,
                sampling,
                self._generator(seed),
            )
        else:
            ids = generate(
                self.model,
                prompt,
                self.max_call_tokens,
                sampling,
                stop_ids=self._stops,
                generator=self._generator(seed),
            )
        text = self.tokenizer.decode(ids)
        return CallOutput(text, parse_call(text, tools), len(prompt), len(ids), constrained)

    def answer(
        self,
        tools: list[ToolSpec],
        request: str,
        call: ToolCall,
        result: str,
        max_new_tokens: int = 32,
        sampling: SamplingConfig = GREEDY,
        seed: int | None = None,
    ) -> TextOutput:
        """Generate the short free-text reply that follows a tool result."""
        budget = self.model.config.block_size - max_new_tokens
        prompt = answer_prompt_ids(self.tokenizer, tools, request, call, result, budget)
        ids = generate(
            self.model,
            prompt,
            max_new_tokens,
            sampling,
            stop_ids=self._stops,
            generator=self._generator(seed),
        )
        return TextOutput(self.tokenizer.decode(ids, skip_special=True), len(prompt), len(ids))

    def complete(
        self,
        text: str,
        max_new_tokens: int = 64,
        sampling: SamplingConfig = GREEDY,
        seed: int | None = None,
    ) -> TextOutput:
        """Plain language-model continuation of untrusted text."""
        prompt = self.tokenizer.encode(text) or [self.tokenizer.special_id("<|endoftext|>")]
        prompt = prompt[-(self.model.config.block_size - max_new_tokens) :]
        ids = generate(
            self.model,
            prompt,
            max_new_tokens,
            sampling,
            stop_ids=self._stops,
            generator=self._generator(seed),
        )
        return TextOutput(self.tokenizer.decode(ids, skip_special=True), len(prompt), len(ids))
