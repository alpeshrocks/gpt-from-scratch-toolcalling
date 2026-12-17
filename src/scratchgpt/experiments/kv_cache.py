"""Key-value cache benchmark: greedy decoding throughput, cached versus uncached."""

from dataclasses import asdict
from typing import Any

import torch

from scratchgpt.experiments.common import THREADS, Paths, hardware, write_json
from scratchgpt.generate import benchmark_kv_cache
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.train import load_model

PROMPT = "Once upon a time, there was a little"
LENGTHS = (32, 64, 128, 224)


def run_kv_benchmark(paths: Paths, repeats: int = 5) -> dict[str, Any]:
    """Runs on the CPU: per-token calls on a model this small are dominated by
    dispatch overhead on a GPU backend, which would hide the effect being measured."""
    torch.set_num_threads(THREADS)
    tokenizer = BPETokenizer.load(paths.tokenizer)
    model = load_model(paths.pretrained, "cpu")
    prompt = tokenizer.encode(PROMPT)
    rows = [asdict(benchmark_kv_cache(model, prompt, length, repeats)) for length in LENGTHS]
    result = {
        "hardware": hardware("cpu"),
        "parameters": model.num_parameters(),
        "block_size": model.config.block_size,
        "decoding": "greedy",
        "statistic": f"median of {repeats} alternating runs after one warm-up",
        "rows": rows,
    }
    write_json(paths.results / "kv_cache" / "benchmark.json", result)
    return result
