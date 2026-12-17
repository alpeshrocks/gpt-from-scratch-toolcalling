"""Text corpora: the bundled self-written stories and a pinned TinyStories slice.

Hugging Face Datasets is used for loading only, in streaming mode, so that a few
megabytes of text are read over HTTP without downloading the full dataset. The
slice is written to a cache directory that git ignores, next to a manifest that
records the dataset revision and a checksum.
"""

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Iterator
from importlib import resources
from pathlib import Path

import torch
from pydantic import BaseModel

from scratchgpt.tokenizer import BPETokenizer

logger = logging.getLogger(__name__)

TINYSTORIES_REPO = "roneneldan/TinyStories"
# Commit of the dataset repository on the Hugging Face Hub, pinned so that the
# slice is the same bytes on every machine.
TINYSTORIES_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
STORY_SEPARATOR = "\n<|endoftext|>\n"

StreamFactory = Callable[[str], Iterable[dict[str, object]]]


class SliceManifest(BaseModel):
    repo: str
    revision: str
    train_stories: int
    train_bytes: int
    val_stories: int
    val_bytes: int
    train_sha256: str
    val_sha256: str


def bundled_stories() -> list[str]:
    """The self-written corpus shipped inside the package (no network needed)."""
    text = resources.files("scratchgpt.data").joinpath("bundled/tiny_corpus.txt").read_text("utf-8")
    return _split_stories(text)


def _split_stories(text: str) -> list[str]:
    return [story.strip() for story in text.split(STORY_SEPARATOR.strip()) if story.strip()]


def _hub_stream(split: str) -> Iterator[dict[str, object]]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "fetching TinyStories needs the optional dependency: uv sync --extra data"
        ) from error
    stream = load_dataset(
        TINYSTORIES_REPO, split=split, streaming=True, revision=TINYSTORIES_REVISION
    )
    yield from stream


def _take_stories(rows: Iterable[dict[str, object]], byte_budget: int) -> list[str]:
    stories: list[str] = []
    used = 0
    for row in rows:
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        size = len(text.encode("utf-8"))
        if used + size > byte_budget and stories:
            break
        stories.append(text)
        used += size
    return stories


def fetch_tinystories(
    cache_dir: Path,
    train_bytes: int = 8_000_000,
    val_bytes: int = 400_000,
    stream_factory: StreamFactory | None = None,
    force: bool = False,
) -> SliceManifest:
    """Stream the first stories of each split until the byte budgets are met.

    `stream_factory` maps a split name to an iterable of rows with a `text`
    field; tests inject a fake so that no network is needed.
    """
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists() and not force:
        manifest = SliceManifest.model_validate_json(manifest_path.read_text("utf-8"))
        if manifest.revision == TINYSTORIES_REVISION:
            logger.info("TinyStories slice already cached in %s", cache_dir)
            return manifest
    factory = stream_factory or _hub_stream
    cache_dir.mkdir(parents=True, exist_ok=True)
    train = _take_stories(factory("train"), train_bytes)
    val = _take_stories(factory("validation"), val_bytes)
    if not train or not val:
        raise RuntimeError("the dataset stream returned no stories")
    train_text, val_text = STORY_SEPARATOR.join(train), STORY_SEPARATOR.join(val)
    (cache_dir / "train.txt").write_text(train_text, encoding="utf-8")
    (cache_dir / "val.txt").write_text(val_text, encoding="utf-8")
    manifest = SliceManifest(
        repo=TINYSTORIES_REPO,
        revision=TINYSTORIES_REVISION,
        train_stories=len(train),
        train_bytes=len(train_text.encode("utf-8")),
        val_stories=len(val),
        val_bytes=len(val_text.encode("utf-8")),
        train_sha256=hashlib.sha256(train_text.encode("utf-8")).hexdigest(),
        val_sha256=hashlib.sha256(val_text.encode("utf-8")).hexdigest(),
    )
    manifest_path.write_text(json.dumps(manifest.model_dump(), indent=2), encoding="utf-8")
    return manifest


def load_slice(cache_dir: Path) -> tuple[list[str], list[str]]:
    """Return (train stories, validation stories) from a cached slice."""
    train_path, val_path = cache_dir / "train.txt", cache_dir / "val.txt"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"no TinyStories slice in {cache_dir}; run `scratchgpt data fetch` first"
        )
    return (
        _split_stories(train_path.read_text("utf-8")),
        _split_stories(val_path.read_text("utf-8")),
    )


def encode_stories(tokenizer: BPETokenizer, stories: Iterable[str]) -> list[int]:
    """Concatenate stories into one token stream, each followed by `<|endoftext|>`."""
    end = tokenizer.special_id("<|endoftext|>")
    ids: list[int] = []
    for story in stories:
        ids.extend(tokenizer.encode(story))
        ids.append(end)
    return ids


def tokenize_stories(
    tokenizer: BPETokenizer, stories: Iterable[str], chunk: int = 2000
) -> torch.Tensor:
    """Like `encode_stories`, but returns a compact int32 tensor built in chunks.

    A Python list of a hundred million token ids costs gigabytes; the tensor
    costs four bytes per token, which is what makes larger slices practical.
    """
    end = tokenizer.special_id("<|endoftext|>")
    parts: list[torch.Tensor] = []
    buffer: list[int] = []
    for count, story in enumerate(stories, start=1):
        buffer.extend(tokenizer.encode(story))
        buffer.append(end)
        if count % chunk == 0:
            parts.append(torch.tensor(buffer, dtype=torch.int32))
            buffer = []
    parts.append(torch.tensor(buffer, dtype=torch.int32))
    return torch.cat(parts)
