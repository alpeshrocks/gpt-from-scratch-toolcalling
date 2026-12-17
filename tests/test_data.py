import json
from pathlib import Path

import pytest

from scratchgpt.data import (
    STORY_SEPARATOR,
    TINYSTORIES_REPO,
    TINYSTORIES_REVISION,
    bundled_stories,
    encode_stories,
    fetch_tinystories,
    load_slice,
    tokenize_stories,
)
from scratchgpt.tokenizer import BPETokenizer


def _fake_stream(split: str) -> list[dict[str, object]]:
    prefix = "train" if split == "train" else "val"
    rows: list[dict[str, object]] = [{"text": f"{prefix} story {i}. " * 5} for i in range(50)]
    rows.insert(3, {"text": "   "})
    return rows


def test_bundled_corpus_needs_no_network() -> None:
    stories = bundled_stories()
    assert len(stories) == 16
    assert all(story and "<|endoftext|>" not in story for story in stories)
    assert stories[0].startswith("The little robot")


def test_encode_stories_appends_the_end_token(tokenizer: BPETokenizer) -> None:
    ids = encode_stories(tokenizer, ["a b", "c"])
    end = tokenizer.special_id("<|endoftext|>")
    assert ids.count(end) == 2 and ids[-1] == end
    assert tokenizer.decode(ids, skip_special=True) == "a bc"


def test_tokenize_stories_matches_the_list_version(tokenizer: BPETokenizer) -> None:
    import torch

    stories = bundled_stories()
    tensor = tokenize_stories(tokenizer, stories, chunk=3)
    assert tensor.dtype == torch.int32
    assert tensor.tolist() == encode_stories(tokenizer, stories)
    assert tokenize_stories(tokenizer, []).numel() == 0


def test_fetch_writes_a_slice_and_a_manifest(tmp_path: Path) -> None:
    manifest = fetch_tinystories(
        tmp_path, train_bytes=600, val_bytes=200, stream_factory=_fake_stream
    )
    assert manifest.repo == TINYSTORIES_REPO and manifest.revision == TINYSTORIES_REVISION
    assert 0 < manifest.train_bytes <= 600 + len(STORY_SEPARATOR) * manifest.train_stories
    train, val = load_slice(tmp_path)
    assert len(train) == manifest.train_stories and len(val) == manifest.val_stories
    assert train[0].startswith("train story 0.") and val[0].startswith("val story 0.")
    assert all(story.strip() for story in train)
    stored = json.loads((tmp_path / "manifest.json").read_text())
    assert stored["train_sha256"] == manifest.train_sha256 and len(stored["val_sha256"]) == 64


def test_fetch_is_cached_and_can_be_forced(tmp_path: Path) -> None:
    calls: list[str] = []

    def counting(split: str) -> list[dict[str, object]]:
        calls.append(split)
        return _fake_stream(split)

    first = fetch_tinystories(tmp_path, 600, 200, stream_factory=counting)
    second = fetch_tinystories(tmp_path, 600, 200, stream_factory=counting)
    assert first == second and calls == ["train", "validation"]
    fetch_tinystories(tmp_path, 600, 200, stream_factory=counting, force=True)
    assert len(calls) == 4


def test_fetch_takes_at_least_one_story_and_rejects_an_empty_stream(tmp_path: Path) -> None:
    manifest = fetch_tinystories(tmp_path / "a", 1, 1, stream_factory=_fake_stream)
    assert manifest.train_stories == 1 and manifest.val_stories == 1
    with pytest.raises(RuntimeError, match="no stories"):
        fetch_tinystories(tmp_path / "b", 100, 100, stream_factory=lambda split: [])
    with pytest.raises(FileNotFoundError, match="scratchgpt data fetch"):
        load_slice(tmp_path / "missing")


@pytest.mark.network
def test_pinned_revision_streams_from_the_hub(tmp_path: Path) -> None:
    pytest.importorskip("datasets")
    import os

    if os.environ.get("SCRATCHGPT_NETWORK_TESTS") != "1":
        pytest.skip("set SCRATCHGPT_NETWORK_TESTS=1 to run tests that need the network")
    manifest = fetch_tinystories(tmp_path, train_bytes=20_000, val_bytes=5_000)
    assert manifest.train_stories > 5
