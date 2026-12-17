"""Ablations at equal steps and equal seeds: positions, normalisation, model size."""

import logging
import statistics
from dataclasses import asdict, dataclass
from typing import Any

import torch

from scratchgpt.config import ModelConfig, NormKind, PositionKind, TrainConfig
from scratchgpt.data import StreamDataset
from scratchgpt.experiments.common import THREADS, Paths, hardware, tokenized_slice, write_json
from scratchgpt.model import GPT
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.train import Trainer, seed_everything

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variant:
    name: str
    pos: PositionKind
    norm: NormKind
    d_model: int
    n_layer: int
    n_head: int


VARIANTS: tuple[Variant, ...] = (
    Variant("rotary + RMSNorm (baseline)", "rotary", "rmsnorm", 128, 4, 4),
    Variant("learned positions + RMSNorm", "learned", "rmsnorm", 128, 4, 4),
    Variant("rotary + LayerNorm", "rotary", "layernorm", 128, 4, 4),
    Variant("smaller model, rotary + RMSNorm", "rotary", "rmsnorm", 64, 2, 2),
)


@dataclass(frozen=True)
class AblationSettings:
    steps: int = 300
    batch_size: int = 32
    block_size: int = 128
    learning_rate: float = 2e-3
    warmup_steps: int = 30
    eval_batches: int = 40
    seeds: tuple[int, ...] = (0, 1)
    device: str = "mps"


def run_ablations(settings: AblationSettings, paths: Paths) -> dict[str, Any]:
    torch.set_num_threads(THREADS)
    tokenizer = BPETokenizer.load(paths.tokenizer)
    train_ids, val_ids = tokenized_slice(tokenizer, paths)
    train = StreamDataset(train_ids, settings.block_size)
    val = StreamDataset(val_ids, settings.block_size)
    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        losses: list[float] = []
        seconds: list[float] = []
        parameters = 0
        for seed in settings.seeds:
            model_config = ModelConfig(
                vocab_size=len(tokenizer),
                block_size=settings.block_size,
                n_layer=variant.n_layer,
                n_head=variant.n_head,
                d_model=variant.d_model,
                pos=variant.pos,
                norm=variant.norm,
            )
            train_config = TrainConfig(
                max_steps=settings.steps,
                batch_size=settings.batch_size,
                learning_rate=settings.learning_rate,
                warmup_steps=settings.warmup_steps,
                eval_interval=0,
                eval_batches=settings.eval_batches,
                seed=seed,
                device=settings.device,
                num_threads=THREADS,
            )
            seed_everything(seed)
            model = GPT(model_config)
            parameters = model.num_parameters()
            summary = Trainer(model, train, val, train_config).fit()
            assert summary.val_loss is not None
            losses.append(summary.val_loss)
            seconds.append(summary.elapsed_seconds)
            logger.info("%s seed %d: validation loss %.4f", variant.name, seed, summary.val_loss)
        rows.append(
            {
                "variant": variant.name,
                **{k: v for k, v in asdict(variant).items() if k != "name"},
                "parameters": parameters,
                "val_loss_by_seed": dict(zip(map(str, settings.seeds), losses, strict=True)),
                "val_loss_mean": statistics.fmean(losses),
                "seed_spread": max(losses) - min(losses),
                "train_seconds_mean": round(statistics.fmean(seconds), 1),
            }
        )
    baseline = rows[0]["val_loss_mean"]
    for row in rows:
        row["delta_vs_baseline"] = row["val_loss_mean"] - baseline
    result = {
        "settings": {**asdict(settings), "seeds": list(settings.seeds)},
        "hardware": hardware(settings.device),
        "noise_level": max(row["seed_spread"] for row in rows),
        "rows": rows,
    }
    write_json(paths.results / "ablations" / "ablations.json", result)
    return result
