from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scratchgpt.data import bundled_stories
from scratchgpt.tokenizer import CHUNK_PATTERN, DEFAULT_SPECIAL_TOKENS, BPETokenizer

SAMPLES = [
    "",
    " ",
    "hello world",
    "  leading and trailing  ",
    "tabs\tand\nnewlines\r\n",
    "naïve café \u2013 \u201cquotes\u201d \u2026 and emoji 🙂🚀",
    "日本語のテキスト と한국어 and العربية",
    'JSON: {"name":"get_weather","arguments":{"city":"Paris","n":-12}}',
    "under_score __dunder__ 12345 3.14",
    "\x00\x01 control \x7f bytes",
]


def test_training_learns_merges_and_is_deterministic() -> None:
    first = BPETokenizer.train(bundled_stories(), vocab_size=400)
    second = BPETokenizer.train(bundled_stories(), vocab_size=400)
    assert first.merges == second.merges
    assert 256 + len(DEFAULT_SPECIAL_TOKENS) < len(first) <= 400


def test_merges_shorten_frequent_words(tokenizer: BPETokenizer) -> None:
    assert len(tokenizer.encode(" the")) == 1
    assert len(tokenizer.encode("the garden was quiet")) < len(b"the garden was quiet")


@pytest.mark.parametrize("text", SAMPLES)
def test_round_trip(tokenizer: BPETokenizer, text: str) -> None:
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_empty_input(tokenizer: BPETokenizer) -> None:
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


@settings(max_examples=200, deadline=None)
@given(st.text())
def test_round_trip_any_unicode(text: str) -> None:
    tokenizer = _property_tokenizer()
    assert tokenizer.decode(tokenizer.encode(text)) == text


@settings(max_examples=100, deadline=None)
@given(st.text())
def test_chunk_pattern_partitions_every_string(text: str) -> None:
    import re

    assert "".join(re.findall(CHUNK_PATTERN, text)) == text


_CACHED: list[BPETokenizer] = []


def _property_tokenizer() -> BPETokenizer:
    if not _CACHED:
        _CACHED.append(BPETokenizer.train(bundled_stories(), vocab_size=400))
    return _CACHED[0]


def test_digits_are_never_merged(tokenizer: BPETokenizer) -> None:
    ids = tokenizer.encode("90210")
    assert [tokenizer.token_bytes(i) for i in ids] == [b"9", b"0", b"2", b"1", b"0"]


def test_special_tokens_only_with_permission(tokenizer: BPETokenizer) -> None:
    end = tokenizer.special_id("<|end|>")
    text = "before<|end|>after"
    assert end not in tokenizer.encode(text)
    allowed = tokenizer.encode(text, allow_special=True)
    assert allowed.count(end) == 1
    assert tokenizer.decode(allowed) == text
    assert tokenizer.decode(allowed, skip_special=True) == "beforeafter"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_ids_follow_the_ordinary_vocabulary(tokenizer: BPETokenizer) -> None:
    ordinary = len(tokenizer.ordinary_token_bytes())
    assert [tokenizer.special_id(t) for t in DEFAULT_SPECIAL_TOKENS] == list(
        range(ordinary, ordinary + len(DEFAULT_SPECIAL_TOKENS))
    )
    assert tokenizer.is_special(ordinary) and not tokenizer.is_special(ordinary - 1)


def test_save_and_load(tokenizer: BPETokenizer, tmp_path: Path) -> None:
    path = tmp_path / "nested" / "tokenizer.json"
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.merges == tokenizer.merges
    assert loaded.special_tokens == tokenizer.special_tokens
    for text in SAMPLES:
        assert loaded.encode(text) == tokenizer.encode(text)


def test_load_rejects_unknown_version(tmp_path: Path) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_text('{"version": 99, "merges": [], "special_tokens": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        BPETokenizer.load(path)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="too small"):
        BPETokenizer.train(["abc"], vocab_size=100)
    with pytest.raises(ValueError, match="unique"):
        BPETokenizer([], ["<a>", "<a>"])
    with pytest.raises(ValueError, match="does not exist"):
        BPETokenizer([(300, 1)])
    with pytest.raises(ValueError, match="outside the vocabulary"):
        BPETokenizer([], []).decode([999])


def test_truncated_character_decodes_with_replacement(tokenizer: BPETokenizer) -> None:
    ids = tokenizer.encode("é")
    assert len(ids) == 2
    assert tokenizer.decode(ids[:1]) == "�"
