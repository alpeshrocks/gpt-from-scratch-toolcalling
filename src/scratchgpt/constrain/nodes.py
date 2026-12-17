"""Regular-language nodes over UTF-8 bytes, advanced by derivatives.

Each node denotes a set of byte strings. `derive(byte)` returns the node for
"what may follow after this byte" (or `None` when the byte is not allowed),
`nullable()` says whether the empty string is in the set, and `min_len()` is the
length of the shortest member. Nodes are immutable and compare by value, so the
set of nodes reachable from a schema is a deterministic automaton that can be
materialised lazily (see `automaton.py`).

The alphabet is bytes rather than Unicode characters because BPE tokens are byte
strings and may end in the middle of a multi-byte character.
"""

from abc import ABC, abstractmethod
from functools import lru_cache

_DIGITS = frozenset(b"0123456789")
_ESCAPABLE = frozenset(b'"\\/bfnrt')
_CONTINUATION = (0x80, 0xBF)

ByteRange = tuple[int, int]


class Node(ABC):
    """Base class: value equality through a precomputed structural key."""

    __slots__ = ("_hash", "_key")

    def __init__(self, *key: object) -> None:
        self._key: tuple[object, ...] = (type(self).__name__, *key)
        self._hash = hash(self._key)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Node) and self._hash == other._hash and self._key == other._key

    def __repr__(self) -> str:
        return f"{self._key[0]}{self._key[1:]!r}"

    @abstractmethod
    def nullable(self) -> bool:
        """Whether the empty byte string belongs to the language."""

    @abstractmethod
    def derive(self, byte: int) -> "Node | None":
        """The language of suffixes after `byte`, or `None` if `byte` cannot come next."""

    @abstractmethod
    def min_len(self) -> int:
        """Length in bytes of the shortest member of the language."""


class Lit(Node):
    """Exactly one byte string. `Lit(b"")` is the empty-string language."""

    __slots__ = ("data",)

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.data = data

    def nullable(self) -> bool:
        return not self.data

    def derive(self, byte: int) -> Node | None:
        if self.data and self.data[0] == byte:
            return Lit(self.data[1:])
        return None

    def min_len(self) -> int:
        return len(self.data)


EPSILON = Lit(b"")


class Digits(Node):
    """Between `low` and `high` decimal digits."""

    __slots__ = ("high", "low")

    def __init__(self, low: int, high: int) -> None:
        super().__init__(low, high)
        self.low, self.high = low, high

    def nullable(self) -> bool:
        return self.low <= 0

    def derive(self, byte: int) -> Node | None:
        if self.high > 0 and byte in _DIGITS:
            return Digits(max(self.low - 1, 0), self.high - 1)
        return None

    def min_len(self) -> int:
        return max(self.low, 0)


class StringBody(Node):
    """The inside of a JSON string up to and including the closing quote.

    Lengths count Unicode characters, as JSON Schema requires. A character is
    counted when its first byte arrives; `pending` holds the allowed ranges of
    its remaining UTF-8 continuation bytes, which also excludes overlong forms,
    surrogates and code points above U+10FFFF.

    Escapes: the two-character ones, plus `\\u00XX` for control characters below
    U+0020, which JSON cannot carry any other way. Other `\\uXXXX` escapes are
    never needed because all other text is emitted directly as UTF-8. `escape`
    is the position inside an escape sequence (0 when outside one).
    """

    __slots__ = ("escape", "max_left", "min_left", "pending")

    # After a backslash and `u`, the remaining bytes must spell 00[01][hex].
    _UNICODE_STAGES: tuple[frozenset[int], ...] = (
        frozenset(b"0"),
        frozenset(b"0"),
        frozenset(b"01"),
        frozenset(b"0123456789abcdefABCDEF"),
    )

    def __init__(
        self, min_left: int, max_left: int, pending: tuple[ByteRange, ...] = (), escape: int = 0
    ) -> None:
        super().__init__(min_left, max_left, pending, escape)
        self.min_left, self.max_left = min_left, max_left
        self.pending, self.escape = pending, escape

    def nullable(self) -> bool:
        return False

    def _started(self, pending: tuple[ByteRange, ...] = (), escape: int = 0) -> Node | None:
        if self.max_left <= 0:
            return None
        return StringBody(max(self.min_left - 1, 0), self.max_left - 1, pending, escape)

    def derive(self, byte: int) -> Node | None:
        if self.escape == 1:
            if byte in _ESCAPABLE:
                return StringBody(self.min_left, self.max_left)
            if byte == 0x75:
                return StringBody(self.min_left, self.max_left, escape=2)
            return None
        if self.escape >= 2:
            if byte not in self._UNICODE_STAGES[self.escape - 2]:
                return None
            following = self.escape + 1 if self.escape < 5 else 0
            return StringBody(self.min_left, self.max_left, escape=following)
        if self.pending:
            low, high = self.pending[0]
            if low <= byte <= high:
                return StringBody(self.min_left, self.max_left, self.pending[1:])
            return None
        if byte == 0x22:
            return EPSILON if self.min_left <= 0 else None
        if byte == 0x5C:
            return self._started(escape=1)
        if byte < 0x20:
            return None
        if byte < 0x80:
            return self._started()
        lead = _utf8_lead(byte)
        return None if lead is None else self._started(pending=lead)

    def min_len(self) -> int:
        in_escape = (0, 1, 4, 3, 2, 1)[self.escape]
        return in_escape + len(self.pending) + self.min_left + 1


def _utf8_lead(byte: int) -> tuple[ByteRange, ...] | None:
    """Allowed ranges for the continuation bytes that follow a UTF-8 lead byte."""
    if 0xC2 <= byte <= 0xDF:
        return (_CONTINUATION,)
    if byte == 0xE0:
        return ((0xA0, 0xBF), _CONTINUATION)
    if byte == 0xED:
        return ((0x80, 0x9F), _CONTINUATION)
    if 0xE1 <= byte <= 0xEF:
        return (_CONTINUATION, _CONTINUATION)
    if byte == 0xF0:
        return ((0x90, 0xBF), _CONTINUATION, _CONTINUATION)
    if 0xF1 <= byte <= 0xF3:
        return (_CONTINUATION, _CONTINUATION, _CONTINUATION)
    if byte == 0xF4:
        return ((0x80, 0x8F), _CONTINUATION, _CONTINUATION)
    return None


class IntRange(Node):
    """A canonical decimal integer in `[low, high]`, given the prefix typed so far.

    Canonical means no leading zeros, no plus sign and no negative zero. A prefix
    is kept alive only while some completion of it lies in the range, so the
    bounds are enforced exactly, not merely by digit count.
    """

    __slots__ = ("high", "low", "text")

    def __init__(self, low: int, high: int, text: str = "") -> None:
        if low > high:
            raise ValueError("empty integer range")
        super().__init__(low, high, text)
        self.low, self.high, self.text = low, high, text

    def nullable(self) -> bool:
        return _int_complete(self.low, self.high, self.text)

    def derive(self, byte: int) -> Node | None:
        char = chr(byte)
        if not (char.isascii() and char.isdigit()) and not (char == "-" and not self.text):
            return None
        text = self.text + char
        if _int_min_extra(self.low, self.high, text) is None:
            return None
        return IntRange(self.low, self.high, text)

    def min_len(self) -> int:
        extra = _int_min_extra(self.low, self.high, self.text)
        if extra is None:
            raise ValueError("integer prefix has no completion")
        return extra


def _int_complete(low: int, high: int, text: str) -> bool:
    digits = text.removeprefix("-")
    if not digits or (len(digits) > 1 and digits[0] == "0") or text == "-0":
        return False
    return low <= int(text) <= high


@lru_cache(maxsize=65536)
def _int_min_extra(low: int, high: int, text: str) -> int | None:
    """Fewest further bytes that turn `text` into an in-range integer, if any."""
    negative = text.startswith("-")
    digits = text.removeprefix("-")
    if not digits:
        options = [
            _int_min_extra(low, high, text + first)
            for first in ("0123456789" if negative else "-0123456789")
        ]
        reachable = [1 + extra for extra in options if extra is not None]
        return min(reachable) if reachable else None
    if digits[0] == "0":
        return 0 if (digits == "0" and not negative and low <= 0 <= high) else None
    widest = max(len(str(abs(low))), len(str(abs(high))))
    prefix = int(digits)
    for extra in range(0, widest - len(digits) + 1):
        smallest = prefix * 10**extra
        largest = smallest + 10**extra - 1
        if negative:
            smallest, largest = -largest, -smallest
        if smallest <= high and largest >= low:
            return extra
    return None


class Seq(Node):
    """Concatenation. Build with `seq()`, which normalises."""

    __slots__ = ("parts",)

    def __init__(self, parts: tuple[Node, ...]) -> None:
        super().__init__(parts)
        self.parts = parts

    def nullable(self) -> bool:
        return all(part.nullable() for part in self.parts)

    def derive(self, byte: int) -> Node | None:
        results: list[Node] = []
        for index, part in enumerate(self.parts):
            derived = part.derive(byte)
            if derived is not None:
                results.append(seq(derived, *self.parts[index + 1 :]))
            if not part.nullable():
                break
        return alt(*results) if results else None

    def min_len(self) -> int:
        return sum(part.min_len() for part in self.parts)


class Alt(Node):
    """Union. Build with `alt()`, which normalises."""

    __slots__ = ("options",)

    def __init__(self, options: frozenset[Node]) -> None:
        super().__init__(options)
        self.options = options

    def nullable(self) -> bool:
        return any(option.nullable() for option in self.options)

    def derive(self, byte: int) -> Node | None:
        results = [d for d in (option.derive(byte) for option in self.options) if d is not None]
        return alt(*results) if results else None

    def min_len(self) -> int:
        return min(option.min_len() for option in self.options)


def seq(*parts: Node) -> Node:
    """Concatenate, flattening nested sequences and fusing adjacent literals."""
    flat: list[Node] = []
    for part in parts:
        for item in part.parts if isinstance(part, Seq) else (part,):
            if isinstance(item, Lit) and flat and isinstance(flat[-1], Lit):
                flat[-1] = Lit(flat[-1].data + item.data)
            elif not (isinstance(item, Lit) and not item.data):
                flat.append(item)
    if not flat:
        return EPSILON
    return flat[0] if len(flat) == 1 else Seq(tuple(flat))


def alt(*options: Node) -> Node:
    """Union, flattening nested unions and removing duplicates."""
    flat: set[Node] = set()
    for option in options:
        if isinstance(option, Alt):
            flat.update(option.options)
        else:
            flat.add(option)
    if not flat:
        raise ValueError("a union needs at least one option")
    if len(flat) == 1:
        return next(iter(flat))
    return Alt(frozenset(flat))
