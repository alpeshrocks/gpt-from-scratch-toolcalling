"""A lazily materialised deterministic automaton over bytes.

States are interned derivative nodes. One automaton is shared by every schema
compiled against it: two tool sets that offer the same tool reach the very same
states once the tool name has been emitted, so their token masks are computed
once.
"""

from scratchgpt.constrain.nodes import Node

DEAD = -1


class Automaton:
    def __init__(self) -> None:
        self._nodes: list[Node] = []
        self._ids: dict[Node, int] = {}
        self._transitions: list[dict[int, int]] = []
        self._accepting: list[bool] = []
        self._min_remaining: list[int] = []

    def __len__(self) -> int:
        return len(self._nodes)

    def state_for(self, node: Node) -> int:
        """Intern a node and return its state id."""
        existing = self._ids.get(node)
        if existing is not None:
            return existing
        state = len(self._nodes)
        self._ids[node] = state
        self._nodes.append(node)
        self._transitions.append({})
        self._accepting.append(node.nullable())
        self._min_remaining.append(node.min_len())
        return state

    def step(self, state: int, byte: int) -> int:
        """Next state after reading `byte`, or `DEAD`."""
        cached = self._transitions[state].get(byte)
        if cached is not None:
            return cached
        derived = self._nodes[state].derive(byte)
        target = DEAD if derived is None else self.state_for(derived)
        self._transitions[state][byte] = target
        return target

    def run(self, state: int, data: bytes) -> int:
        for byte in data:
            state = self.step(state, byte)
            if state == DEAD:
                return DEAD
        return state

    def accepting(self, state: int) -> bool:
        return self._accepting[state]

    def min_remaining(self, state: int) -> int:
        """Fewest bytes that lead from `state` to an accepting state."""
        return self._min_remaining[state]

    def matches(self, start: int, data: bytes) -> bool:
        end = self.run(start, data)
        return end != DEAD and self.accepting(end)
