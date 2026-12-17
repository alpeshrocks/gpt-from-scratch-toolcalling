"""Checkpoint files: everything needed to continue a run bit for bit."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from scratchgpt.config import ModelConfig, TrainConfig
from scratchgpt.model.gpt import GPT

FORMAT_VERSION = 1


@dataclass
class Checkpoint:
    step: int
    model_state: dict[str, torch.Tensor]
    optimizer_state: dict[str, Any] | None
    scaler_state: dict[str, Any] | None
    sampler_state: torch.Tensor | None
    torch_rng_state: torch.Tensor | None
    model_config: dict[str, Any] | None
    train_config: dict[str, Any] | None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": FORMAT_VERSION,
            "step": self.step,
            "model_state": self.model_state,
            "optimizer_state": self.optimizer_state,
            "scaler_state": self.scaler_state,
            "sampler_state": self.sampler_state,
            "torch_rng_state": self.torch_rng_state,
            "model_config": self.model_config,
            "train_config": self.train_config,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Checkpoint":
        # weights_only keeps unpickling to tensors and plain containers, so a
        # checkpoint from an untrusted source cannot run code on load.
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported checkpoint version: {payload.get('format_version')!r}")
        return cls(
            step=int(payload["step"]),
            model_state=payload["model_state"],
            optimizer_state=payload["optimizer_state"],
            scaler_state=payload["scaler_state"],
            sampler_state=payload["sampler_state"],
            torch_rng_state=payload["torch_rng_state"],
            model_config=payload["model_config"],
            train_config=payload["train_config"],
        )


def save_model(model: GPT, path: Path, step: int = 0) -> None:
    """Write weights and configuration only (no optimiser state)."""
    Checkpoint(
        step=step,
        model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        optimizer_state=None,
        scaler_state=None,
        sampler_state=None,
        torch_rng_state=None,
        model_config=model.config.to_dict(),
        train_config=None,
    ).save(path)


def load_model(path: Path, device: str = "cpu") -> GPT:
    """Rebuild a GPT from a checkpoint and put it in evaluation mode."""
    checkpoint = Checkpoint.load(path)
    if checkpoint.model_config is None:
        raise ValueError(f"{path} does not contain a model configuration")
    model = GPT(ModelConfig.from_dict(checkpoint.model_config))
    model.load_state_dict(checkpoint.model_state)
    model.to(device)
    model.eval()
    return model


def train_config_of(path: Path) -> TrainConfig | None:
    checkpoint = Checkpoint.load(path)
    if checkpoint.train_config is None:
        return None
    return TrainConfig.from_dict(checkpoint.train_config)
