"""Lift the byte automaton to the BPE vocabulary.

For an automaton state, a token is allowed when its whole byte string can be
read from that state. The vocabulary is stored as a byte trie and walked
together with the automaton, so a dead byte prunes every token that shares the
prefix. The result per state is cached.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from scratchgpt.constrain.automaton import DEAD, Automaton

IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class StateTokens:
    """Tokens readable from one state, sorted by token id."""

    token_ids: IntArray
    next_states: IntArray
    min_remaining: IntArray


class TokenIndex:
    def __init__(self, automaton: Automaton, token_bytes: Sequence[bytes]) -> None:
        missing = set(range(256)) - {data[0] for data in token_bytes if len(data) == 1}
        if missing:
            raise ValueError(
                "the vocabulary must contain every single byte, otherwise the decoder "
                "cannot guarantee that it finishes within its token budget"
            )
        self.automaton = automaton
        self.vocab_size = len(token_bytes)
        self._children: list[dict[int, int]] = [{}]
        self._tokens_at: list[list[int]] = [[]]
        for token_id, data in enumerate(token_bytes):
            if not data:
                continue
            node = 0
            for byte in data:
                child = self._children[node].get(byte)
                if child is None:
                    child = len(self._children)
                    self._children[node][byte] = child
                    self._children.append({})
                    self._tokens_at.append([])
                node = child
            self._tokens_at[node].append(token_id)
        self._cache: dict[int, StateTokens] = {}

    def tokens(self, state: int) -> StateTokens:
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        automaton = self.automaton
        pairs: list[tuple[int, int]] = []
        stack: list[tuple[int, int]] = [(0, state)]
        while stack:
            trie_node, current = stack.pop()
            for byte, child in self._children[trie_node].items():
                target = automaton.step(current, byte)
                if target == DEAD:
                    continue
                for token_id in self._tokens_at[child]:
                    pairs.append((token_id, target))
                stack.append((child, target))
        pairs.sort()
        token_ids = np.fromiter((p[0] for p in pairs), dtype=np.int64, count=len(pairs))
        next_states = np.fromiter((p[1] for p in pairs), dtype=np.int64, count=len(pairs))
        min_remaining = np.fromiter(
            (automaton.min_remaining(p[1]) for p in pairs), dtype=np.int64, count=len(pairs)
        )
        result = StateTokens(token_ids, next_states, min_remaining)
        self._cache[state] = result
        return result

    def clear(self) -> None:
        self._cache.clear()
