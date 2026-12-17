"""Shared plumbing for the measured experiments: paths, hardware record, token cache."""

import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from scratchgpt.data import SliceManifest, encode_stories, load_slice
from scratchgpt.tokenizer import BPETokenizer

THREADS = 4


@dataclass(frozen=True)
class Paths:
    """Where experiments read and write. Only `results` is kept in git."""

    data: Path = Path("data/cache")
    runs: Path = Path("runs")
    results: Path = Path("results")

    @property
    def tokenizer(self) -> Path:
        return self.runs / "tokenizer.json"

    @property
    def pretrained(self) -> Path:
        return self.runs / "pretrain" / "model.pt"

    @property
    def finetuned(self) -> Path:
        return self.runs / "toolcall" / "full.pt"


def pick_device(name: str) -> str:
    """Resolve `auto` to MPS or CUDA when present, otherwise the CPU."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def hardware(device: str) -> dict[str, Any]:
    """The conditions a measurement was taken under, stored next to every result."""
    return {
        "machine": platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": device,
        "threads": THREADS,
        "load_average_1m": round(os.getloadavg()[0], 1) if hasattr(os, "getloadavg") else None,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest(paths: Paths) -> SliceManifest:
    return SliceManifest.model_validate_json((paths.data / "manifest.json").read_text("utf-8"))


def tokenized_slice(tokenizer: BPETokenizer, paths: Paths) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids of the cached TinyStories slice, encoded once and stored under `runs/`."""
    manifest = load_manifest(paths)
    cache = paths.runs / "tokens.pt"
    key = f"{manifest.train_sha256}:{manifest.val_sha256}:{len(tokenizer)}:{len(tokenizer.merges)}"
    if cache.exists():
        payload = torch.load(cache, weights_only=True)
        if payload.get("key") == key:
            return payload["train"], payload["val"]
    train_stories, val_stories = load_slice(paths.data)
    train = torch.tensor(encode_stories(tokenizer, train_stories), dtype=torch.long)
    val = torch.tensor(encode_stories(tokenizer, val_stories), dtype=torch.long)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"key": key, "train": train, "val": val}, cache)
    return train, val
