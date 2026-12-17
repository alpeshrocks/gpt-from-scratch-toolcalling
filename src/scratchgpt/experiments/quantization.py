"""Quantisation table: validation loss, size and decoding speed at 32, 8 and 4 bits."""

import math
import time
from typing import Any

import torch

from scratchgpt.data import StreamDataset, fixed_batches
from scratchgpt.experiments.common import THREADS, Paths, hardware, tokenized_slice, write_json
from scratchgpt.generate import GREEDY, generate
from scratchgpt.model import GPT
from scratchgpt.quantize import float_nbytes, quantize_model, save_quantized
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.train import load_model

EVAL_BATCHES = 40
EVAL_BATCH_SIZE = 16
SPEED_TOKENS = 128
SPEED_ROUNDS = 5


@torch.no_grad()
def _val_loss(model: GPT, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    model.eval()
    return sum(float(model.loss(x, y).item()) for x, y in batches) / len(batches)


def _tokens_per_second(models: list[GPT], prompt: list[int]) -> list[float]:
    """Median greedy throughput per model, measured in interleaved rounds.

    All variants run the same float32 kernels, so any difference is measurement
    noise; alternating the models inside each round spreads that noise evenly.
    """
    generate(models[0], prompt, SPEED_TOKENS, GREEDY)
    rates: list[list[float]] = [[] for _ in models]
    for _ in range(SPEED_ROUNDS):
        for index, model in enumerate(models):
            started = time.perf_counter()
            produced = generate(model, prompt, SPEED_TOKENS, GREEDY)
            rates[index].append(len(produced) / (time.perf_counter() - started))
    return [sorted(values)[SPEED_ROUNDS // 2] for values in rates]


def run_quantization(paths: Paths) -> dict[str, Any]:
    torch.set_num_threads(THREADS)
    tokenizer = BPETokenizer.load(paths.tokenizer)
    model = load_model(paths.pretrained, "cpu")
    _, val_ids = tokenized_slice(tokenizer, paths)
    batches = fixed_batches(
        StreamDataset(val_ids, model.config.block_size), EVAL_BATCHES, EVAL_BATCH_SIZE, seed=0
    )
    prompt = tokenizer.encode("Once upon a time")
    full_bytes = float_nbytes(model)
    base_loss = _val_loss(model, batches)
    rows: list[dict[str, Any]] = [
        {
            "variant": "float32 (reference)",
            "bits": 32,
            "weight_bytes": full_bytes,
            "file_bytes": paths.pretrained.stat().st_size,
            "compression": 1.0,
            "val_loss": base_loss,
            "val_loss_delta": 0.0,
            "perplexity": math.exp(base_loss),
        }
    ]
    models = [model]
    for name, bits, clip in (
        ("8-bit, per-row min-max", 8, False),
        ("4-bit, per-row min-max", 4, False),
        ("4-bit, per-row clip search", 4, True),
    ):
        quantized = quantize_model(model, bits, clip_search=clip)
        file_bytes = save_quantized(
            quantized, paths.runs / "quantized" / f"int{bits}{'_clip' if clip else ''}.pt"
        )
        restored = GPT(model.config)
        restored.load_state_dict(quantized.state_dict())
        loss = _val_loss(restored, batches)
        rows.append(
            {
                "variant": name,
                "bits": bits,
                "weight_bytes": quantized.nbytes(),
                "file_bytes": file_bytes,
                "compression": full_bytes / quantized.nbytes(),
                "val_loss": loss,
                "val_loss_delta": loss - base_loss,
                "perplexity": math.exp(loss),
            }
        )
        models.append(restored)
    for row, rate in zip(rows, _tokens_per_second(models, prompt), strict=True):
        row["tokens_per_s"] = rate
    result = {
        "hardware": hardware("cpu"),
        "parameters": model.num_parameters(),
        "evaluation": f"{EVAL_BATCHES} fixed batches of {EVAL_BATCH_SIZE} x "
        f"{model.config.block_size} validation tokens",
        "speed": f"greedy with the cache, {SPEED_TOKENS} new tokens, median of {SPEED_ROUNDS} "
        "interleaved rounds",
        "note": "weights are expanded to float32 at load time, so every row runs the same "
        "kernels and differences in tokens per second are measurement noise; the float32 "
        "file also stores the tied matrix twice",
        "rows": rows,
    }
    write_json(paths.results / "quantization" / "table.json", result)
    return result
