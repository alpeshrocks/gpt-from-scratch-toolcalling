import json
from typing import Any

import jsonschema
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from scratchgpt.constrain import (
    Automaton,
    SchemaConstrainer,
    TokenIndex,
    compile_schema,
    constrained_generate,
    constrained_sample,
    validate,
)
from scratchgpt.generate import GREEDY, SamplingConfig
from scratchgpt.model import GPT
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall import TOOL_UNIVERSE, parse_call, tool_call_schema
from test_constrain_schema import schemas


class RandomLogits:
    """A stand-in model: fresh random logits at every step."""

    def __init__(self, vocab_size: int, seed: int, bias_to: int | None = None) -> None:
        self._generator = torch.Generator().manual_seed(seed)
        self._vocab_size = vocab_size
        self._bias_to = bias_to
        self.appended: list[int] = []

    def logits(self) -> torch.Tensor:
        logits = torch.randn(self._vocab_size, generator=self._generator) * 3.0
        if self._bias_to is not None:
            logits[self._bias_to] += 50.0
        return logits

    def append(self, token_id: int) -> None:
        self.appended.append(token_id)


def _decode(tokenizer: BPETokenizer, ids: list[int]) -> str:
    return tokenizer.decode_bytes(ids).decode("utf-8")


def test_token_index_agrees_with_brute_force(tokenizer: BPETokenizer) -> None:
    automaton = Automaton()
    token_bytes = tokenizer.ordinary_token_bytes()
    index = TokenIndex(automaton, token_bytes)
    schema = {"type": "object", "properties": {"city": {"type": "string", "maxLength": 5},
                                               "n": {"type": "integer", "minimum": 3,
                                                     "maximum": 40}},
              "required": ["city"]}  # fmt: skip
    start = automaton.state_for(compile_schema(schema))
    for prefix in (b"", b'{"city":"', b'{"city":"Pa', b'{"city":"Paris"', b'{"city":"x","n":',
                   b'{"city":"x","n":4'):  # fmt: skip
        state = automaton.run(start, prefix)
        assert state != -1
        allowed = index.tokens(state)
        expected = {
            token_id: automaton.run(state, data)
            for token_id, data in enumerate(token_bytes)
            if automaton.run(state, data) != -1
        }
        assert dict(zip(allowed.token_ids.tolist(), allowed.next_states.tolist(),
                        strict=True)) == expected  # fmt: skip
        assert allowed.token_ids.tolist() == sorted(expected)
        assert all(
            remaining == automaton.min_remaining(target)
            for remaining, target in zip(allowed.min_remaining.tolist(),
                                         allowed.next_states.tolist(), strict=True)
        )  # fmt: skip


def test_multi_byte_tokens_cross_structural_boundaries(tokenizer: BPETokenizer) -> None:
    """Some learned token spans several JSON structural characters, and is still allowed."""
    constrainer = SchemaConstrainer(tokenizer)
    constraint = constrainer.compile(tool_call_schema(list(TOOL_UNIVERSE[:3])))
    allowed = constraint.index.tokens(constraint.start)
    spans = [tokenizer.token_bytes(t) for t in allowed.token_ids.tolist()]
    assert b"{" in spans
    assert any(len(span) > 1 for span in spans)


def test_token_index_needs_every_byte() -> None:
    with pytest.raises(ValueError, match="every single byte"):
        TokenIndex(Automaton(), [b"a", b"b"])


@settings(max_examples=120, deadline=None)
@given(schemas, st.integers(0, 10_000), st.sampled_from([0.0, 0.7, 1.5]))
def test_every_constrained_sample_parses_and_validates(
    schema: dict[str, Any], seed: int, temperature: float
) -> None:
    tokenizer = _tokenizer()
    constraint = _constrainer().compile(schema)
    stop = tokenizer.special_id("<|end|>")
    source = RandomLogits(len(tokenizer), seed)
    sampling = SamplingConfig(temperature=temperature, top_k=20 if temperature else None)
    budget = constraint.min_tokens + 24
    ids = constrained_sample(source, constraint, budget, stop, sampling,
                             torch.Generator().manual_seed(seed))  # fmt: skip
    assert len(ids) <= budget
    assert source.appended == ids
    instance = json.loads(_decode(tokenizer, ids))
    assert validate(instance, schema) == []
    assert jsonschema.Draft202012Validator(schema).is_valid(instance)


@settings(max_examples=60, deadline=None)
@given(schemas, st.integers(0, 10_000))
def test_the_tightest_budget_still_yields_a_valid_document(
    schema: dict[str, Any], seed: int
) -> None:
    """A budget equal to the shortest document in bytes is always enough.

    Multi-byte tokens may finish a longer document within the same number of
    steps, so only validity and the step count are asserted.
    """
    tokenizer = _tokenizer()
    constraint = _constrainer().compile(schema)
    stop = tokenizer.special_id("<|end|>")
    ids = constrained_sample(RandomLogits(len(tokenizer), seed), constraint,
                             constraint.min_tokens, stop,
                             SamplingConfig(temperature=1.0))  # fmt: skip
    assert len(ids) <= constraint.min_tokens
    assert jsonschema.Draft202012Validator(schema).is_valid(json.loads(_decode(tokenizer, ids)))


def test_budget_below_the_shortest_document_is_an_error(tokenizer: BPETokenizer) -> None:
    constraint = SchemaConstrainer(tokenizer).compile({"type": "boolean"})
    stop = tokenizer.special_id("<|end|>")
    with pytest.raises(ValueError, match="shortest valid output"):
        constrained_sample(RandomLogits(len(tokenizer), 0), constraint, 3, stop)
    with pytest.raises(ValueError, match="special token"):
        constrained_sample(RandomLogits(len(tokenizer), 0), constraint, 10, stop_id=65)


def test_a_model_that_wants_to_stop_early_cannot(tokenizer: BPETokenizer) -> None:
    """The stop token is masked until the document is complete, however likely it is."""
    stop = tokenizer.special_id("<|end|>")
    schema = tool_call_schema(list(TOOL_UNIVERSE))
    constraint = SchemaConstrainer(tokenizer).compile(schema)
    source = RandomLogits(len(tokenizer), 3, bias_to=stop)
    ids = constrained_sample(source, constraint, 120, stop)
    parsed = parse_call(_decode(tokenizer, ids), list(TOOL_UNIVERSE))
    assert parsed.schema_valid and parsed.call is not None


def test_a_model_that_never_stops_is_cut_off_validly(tokenizer: BPETokenizer) -> None:
    """Unbounded-looking output (a long string) must still close within the budget."""
    stop = tokenizer.special_id("<|end|>")
    letter = tokenizer.encode("a")[0]
    schema = {"type": "object", "properties": {"text": {"type": "string", "maxLength": 500}},
              "required": ["text"]}  # fmt: skip
    constraint = SchemaConstrainer(tokenizer).compile(schema)
    ids = constrained_sample(RandomLogits(len(tokenizer), 1, bias_to=letter), constraint, 30, stop)
    assert len(ids) == 30
    value = json.loads(_decode(tokenizer, ids))
    # The model gets its way until the budget forces the closing quote and brace.
    assert "a" * 10 in value["text"]


def test_constrained_generation_with_the_real_model(
    tiny_model: GPT, tokenizer: BPETokenizer
) -> None:
    """An untrained model emits a valid call under the constraint, and junk without it."""
    tools = list(TOOL_UNIVERSE)
    constraint = SchemaConstrainer(tokenizer).compile(tool_call_schema(tools))
    stop = tokenizer.special_id("<|end|>")
    prompt = tokenizer.encode("What is the weather in Paris?")
    for seed in range(5):
        ids = constrained_generate(tiny_model, prompt, constraint, 120, stop,
                                   SamplingConfig(temperature=1.0),
                                   torch.Generator().manual_seed(seed))  # fmt: skip
        assert parse_call(_decode(tokenizer, ids), tools).schema_valid
    greedy = constrained_generate(tiny_model, prompt, constraint, 120, stop, GREEDY)
    assert greedy == constrained_generate(tiny_model, prompt, constraint, 120, stop, GREEDY)


def test_constrainer_caches_and_recovers_from_growth(
    tokenizer: BPETokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    constrainer = SchemaConstrainer(tokenizer)
    first = constrainer.compile({"type": "boolean"})
    assert constrainer.compile({"type": "boolean"}) is first
    assert first.accepts(b"true") and not first.accepts(b"tru")
    monkeypatch.setattr("scratchgpt.constrain.decode._MAX_STATES", 0)
    second = constrainer.compile({"type": "null"})
    assert second.index is not first.index
    assert second.accepts(b"null")


_STATE: dict[str, Any] = {}


def _tokenizer() -> BPETokenizer:
    if "tokenizer" not in _STATE:
        from conftest import _training_texts

        _STATE["tokenizer"] = BPETokenizer.train(_training_texts(), vocab_size=700)
    return _STATE["tokenizer"]  # type: ignore[no-any-return]


def _constrainer() -> SchemaConstrainer:
    if "constrainer" not in _STATE:
        _STATE["constrainer"] = SchemaConstrainer(_tokenizer())
    return _STATE["constrainer"]  # type: ignore[no-any-return]
