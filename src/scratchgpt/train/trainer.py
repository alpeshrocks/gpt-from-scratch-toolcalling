"""The training loop.

One `Trainer` owns the model, the optimiser, the gradient scaler and the batch
sampler, and can write all of that state to a checkpoint. Resuming from a
checkpoint continues with exactly the batches, learning rates and optimiser
moments that an uninterrupted run would have used.
"""

import logging
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor, nn

from scratchgpt.config import TrainConfig
from scratchgpt.data.batching import BatchSource, fixed_batches
from scratchgpt.train.checkpoint import Checkpoint
from scratchgpt.train.metrics import MetricSink
from scratchgpt.train.optim import lr_at, param_groups

logger = logging.getLogger(__name__)


class LossModel(Protocol):
    """Anything the trainer can optimise: a module with a `loss(inputs, targets)`."""

    def loss(self, idx: Tensor, targets: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class TrainSummary:
    step: int
    train_loss: float
    val_loss: float | None
    elapsed_seconds: float
    tokens_seen: int


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)


def autocast_for(device: torch.device, enabled: bool) -> AbstractContextManager[object]:
    """Mixed precision where the device supports it.

    CUDA and MPS use float16; the CPU uses bfloat16. Only CUDA needs a gradient
    scaler, which the trainer creates separately.
    """
    if not enabled:
        return nullcontext()
    dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_source: BatchSource,
        val_source: BatchSource | None,
        config: TrainConfig,
        sinks: Sequence[MetricSink] = (),
        model_config: dict[str, object] | None = None,
    ) -> None:
        if not callable(getattr(model, "loss", None)):
            raise TypeError("the model must define loss(inputs, targets)")
        torch.set_num_threads(config.num_threads)
        self.config = config
        self.device = torch.device(config.device)
        self.model = model.to(self.device)
        self._loss_model: LossModel = model  # type: ignore[assignment]
        self.train_source = train_source
        self.val_source = val_source
        self.sinks = list(sinks)
        self.model_config = model_config
        self.optimizer = torch.optim.AdamW(
            param_groups(model, config.weight_decay),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
        )
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=config.amp and self.device.type == "cuda"
        )
        self.sampler = torch.Generator().manual_seed(config.seed)
        torch.manual_seed(config.seed)
        self.step = 0
        self.tokens_seen = 0
        self._recent_losses: list[float] = []

    # ------------------------------------------------------------- single steps

    def train_step(self) -> tuple[float, float, float]:
        """Apply one optimiser update; return (loss, learning rate, gradient norm)."""
        config = self.config
        rate = lr_at(self.step, config)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(config.grad_accum):
            inputs, targets = self.train_source.sample(self.sampler, config.batch_size)
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            with autocast_for(self.device, config.amp):
                loss = self._loss_model.loss(inputs, targets) / config.grad_accum
            scaled: Tensor = self.scaler.scale(loss)
            scaled.backward()  # type: ignore[no-untyped-call]
            total += float(loss.item())
            self.tokens_seen += int(inputs.numel())
        self.scaler.unscale_(self.optimizer)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        max_norm = config.grad_clip if config.grad_clip > 0 else float("inf")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm))
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.step += 1
        return total, rate, grad_norm

    @torch.no_grad()
    def evaluate(self) -> float | None:
        if self.val_source is None:
            return None
        config = self.config
        self.model.eval()
        losses = []
        for inputs, targets in fixed_batches(
            self.val_source, config.eval_batches, config.batch_size, config.seed
        ):
            with autocast_for(self.device, config.amp):
                loss = self._loss_model.loss(inputs.to(self.device), targets.to(self.device))
            losses.append(float(loss.item()))
        self.model.train()
        return sum(losses) / len(losses)

    # ------------------------------------------------------------------- loop

    def fit(
        self,
        until_step: int | None = None,
        checkpoint_path: Path | None = None,
        on_step: Callable[["Trainer"], None] | None = None,
    ) -> TrainSummary:
        """Train until `until_step` (default: `config.max_steps`)."""
        config = self.config
        target = config.max_steps if until_step is None else min(until_step, config.max_steps)
        started = time.perf_counter()
        tokens_at_start = self.tokens_seen
        val_loss: float | None = None
        while self.step < target:
            loss, rate, grad_norm = self.train_step()
            self._recent_losses = [*self._recent_losses[-49:], loss]
            elapsed = time.perf_counter() - started
            if self.step % config.log_interval == 0 or self.step == target:
                self._log(
                    {
                        "step": self.step,
                        "split": "train",
                        "loss": loss,
                        "lr": rate,
                        "grad_norm": grad_norm,
                        "elapsed_s": round(elapsed, 3),
                        "tokens_per_s": round(
                            (self.tokens_seen - tokens_at_start) / max(elapsed, 1e-9), 1
                        ),
                    }
                )
            at_eval = config.eval_interval > 0 and self.step % config.eval_interval == 0
            if (at_eval or self.step == target) and self.val_source is not None:
                val_loss = self.evaluate()
                self._log({"step": self.step, "split": "val", "loss": val_loss})
                logger.info("step %d: train %.4f, validation %.4f", self.step, loss, val_loss)
            if (
                checkpoint_path is not None
                and config.checkpoint_interval > 0
                and self.step % config.checkpoint_interval == 0
            ):
                self.save_checkpoint(checkpoint_path)
            if on_step is not None:
                on_step(self)
        if checkpoint_path is not None:
            self.save_checkpoint(checkpoint_path)
        recent = self._recent_losses or [float("nan")]
        return TrainSummary(
            step=self.step,
            train_loss=sum(recent) / len(recent),
            val_loss=val_loss,
            elapsed_seconds=time.perf_counter() - started,
            tokens_seen=self.tokens_seen,
        )

    def _log(self, record: dict[str, object]) -> None:
        for sink in self.sinks:
            sink.log(record)

    # ------------------------------------------------------------ checkpoints

    def save_checkpoint(self, path: Path) -> None:
        Checkpoint(
            step=self.step,
            model_state={k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            optimizer_state=self.optimizer.state_dict(),
            scaler_state=self.scaler.state_dict(),
            sampler_state=self.sampler.get_state(),
            torch_rng_state=torch.get_rng_state(),
            model_config=self.model_config,
            train_config=self.config.to_dict(),
        ).save(path)

    def load_checkpoint(self, path: Path) -> None:
        """Restore every piece of state that influences the remaining steps."""
        checkpoint = Checkpoint.load(path)
        if checkpoint.optimizer_state is None or checkpoint.sampler_state is None:
            raise ValueError(f"{path} holds weights only and cannot resume a run")
        self.model.load_state_dict(checkpoint.model_state)
        self.optimizer.load_state_dict(checkpoint.optimizer_state)
        if checkpoint.scaler_state is not None:
            self.scaler.load_state_dict(checkpoint.scaler_state)
        self.sampler.set_state(checkpoint.sampler_state)
        if checkpoint.torch_rng_state is not None:
            torch.set_rng_state(checkpoint.torch_rng_state)
        self.step = checkpoint.step
