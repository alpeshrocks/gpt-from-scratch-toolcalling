"""Model and training configuration.

Plain dataclasses: these values never cross a process boundary except as the JSON
stored inside a checkpoint, and keeping them free of validation logic makes the
ablation switches easy to read.
"""

from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

PositionKind = Literal["rotary", "learned"]
NormKind = Literal["rmsnorm", "layernorm"]


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 192
    mlp_ratio: int = 4
    dropout: float = 0.0
    pos: PositionKind = "rotary"
    norm: NormKind = "rmsnorm"
    tie_weights: bool = True
    rope_base: float = 10_000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if self.pos == "rotary" and (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("rotary embeddings need an even head dimension")
        if self.pos not in ("rotary", "learned"):
            raise ValueError(f"unknown position kind: {self.pos!r}")
        if self.norm not in ("rmsnorm", "layernorm"):
            raise ValueError(f"unknown norm kind: {self.norm!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class TrainConfig:
    max_steps: int = 1000
    batch_size: int = 32
    grad_accum: int = 1
    learning_rate: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 200
    eval_batches: int = 20
    log_interval: int = 10
    checkpoint_interval: int = 0
    seed: int = 0
    device: str = "cpu"
    amp: bool = False
    num_threads: int = 4

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.batch_size < 1 or self.grad_accum < 1:
            raise ValueError("max_steps, batch_size and grad_accum must be positive")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
