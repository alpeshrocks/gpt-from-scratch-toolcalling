"""Schema-constrained sampling.

At every step the logits of tokens that the automaton cannot read are set to
minus infinity. Two things make the output valid by construction rather than
usually valid:

- a token is only allowed if the state it leads to can still reach acceptance
  within the remaining token budget (every byte is a token, so a state that
  needs `n` more bytes needs at most `n` more tokens);
- the stop token is only allowed in an accepting state.
"""

import json
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from scratchgpt.constrain.automaton import Automaton
from scratchgpt.constrain.schema import Schema, compile_schema
from scratchgpt.constrain.token_index import TokenIndex
from scratchgpt.generate import GREEDY, Decoder, SamplingConfig, sample_token
from scratchgpt.model.gpt import GPT
from scratchgpt.tokenizer import BPETokenizer

_MAX_STATES = 200_000
_MAX_COMPILED = 256


class LogitSource(Protocol):
    """Next-token logits for a growing sequence; `generate.Decoder` is one."""

    def logits(self) -> Tensor: ...

    def append(self, token_id: int) -> None: ...


@dataclass(frozen=True)
class Constraint:
    """A compiled schema: a start state in a shared automaton."""

    index: TokenIndex
    start: int

    @property
    def min_tokens(self) -> int:
        """A token budget below this cannot be guaranteed to finish."""
        return self.index.automaton.min_remaining(self.start)

    def accepts(self, data: bytes) -> bool:
        return self.index.automaton.matches(self.start, data)


class SchemaConstrainer:
    """Compiles schemas against one tokenizer and caches the results."""

    def __init__(self, tokenizer: BPETokenizer) -> None:
        self._token_bytes = tokenizer.ordinary_token_bytes()
        self._compiled: OrderedDict[str, Constraint] = OrderedDict()
        self._reset()

    def _reset(self) -> None:
        self._index = TokenIndex(Automaton(), self._token_bytes)
        self._compiled.clear()

    def compile(self, schema: Schema) -> Constraint:
        key = json.dumps(schema, sort_keys=False)
        cached = self._compiled.get(key)
        if cached is not None:
            self._compiled.move_to_end(key)
            return cached
        # The automaton only ever grows; start afresh before a long-lived server
        # that sees many distinct schemas can exhaust memory.
        if len(self._index.automaton) > _MAX_STATES:
            self._reset()
        node = compile_schema(schema)
        constraint = Constraint(self._index, self._index.automaton.state_for(node))
        self._compiled[key] = constraint
        if len(self._compiled) > _MAX_COMPILED:
            self._compiled.popitem(last=False)
        return constraint


def constrained_sample(
    source: LogitSource,
    constraint: Constraint,
    max_new_tokens: int,
    stop_id: int,
    sampling: SamplingConfig = GREEDY,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Sample token ids whose bytes form a document accepted by the constraint.

    Raises `ValueError` when `max_new_tokens` is smaller than the shortest valid
    document, because then no valid output exists.
    """
    index, automaton = constraint.index, constraint.index.automaton
    if stop_id < index.vocab_size:
        raise ValueError("the stop token must be a special token outside the ordinary vocabulary")
    if max_new_tokens < constraint.min_tokens:
        raise ValueError(
            f"max_new_tokens={max_new_tokens} is below the shortest valid output "
            f"({constraint.min_tokens} bytes)"
        )
    state = constraint.start
    produced: list[int] = []
    while len(produced) < max_new_tokens:
        remaining_after = max_new_tokens - len(produced) - 1
        allowed = index.tokens(state)
        feasible = allowed.min_remaining <= remaining_after
        can_stop = automaton.accepting(state)
        if not feasible.any():
            break
        logits = source.logits().detach().float().cpu()
        masked = torch.full_like(logits, float("-inf"))
        ids = torch.from_numpy(allowed.token_ids[feasible])
        masked[ids] = logits[ids]
        if can_stop:
            masked[stop_id] = logits[stop_id]
        token = sample_token(masked, sampling, generator)
        if token == stop_id and can_stop:
            break
        position = int(np.searchsorted(allowed.token_ids, token))
        state = int(allowed.next_states[position])
        produced.append(token)
        source.append(token)
    if not automaton.accepting(state):
        raise RuntimeError("constrained decoding ended in a non-accepting state")
    return produced


@torch.no_grad()
def constrained_generate(
    model: GPT,
    prompt_ids: Sequence[int],
    constraint: Constraint,
    max_new_tokens: int,
    stop_id: int,
    sampling: SamplingConfig = GREEDY,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Run `constrained_sample` on the model with the key-value cache."""
    was_training = model.training
    model.eval()
    try:
        decoder = Decoder(model, prompt_ids, use_cache=True)
        return constrained_sample(decoder, constraint, max_new_tokens, stop_id, sampling, generator)
    finally:
        model.train(was_training)
