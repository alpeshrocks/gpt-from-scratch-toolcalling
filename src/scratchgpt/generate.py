"""Sampling: temperature, top-k, nucleus (top-p), and cached generation."""

import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from scratchgpt.model.gpt import GPT


@dataclass(frozen=True)
class SamplingConfig:
    """`temperature == 0` means greedy decoding; filters are applied after scaling."""

    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must lie in (0, 1]")


GREEDY = SamplingConfig(temperature=0.0)


def filter_logits(logits: Tensor, top_k: int | None, top_p: float | None) -> Tensor:
    """Set logits outside the top-k set and outside the nucleus to minus infinity.

    The nucleus is the smallest prefix of the sorted distribution whose mass
    reaches `top_p`; the most likely token always survives.
    """
    logits = logits.clone()
    if top_k is not None and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits[logits < kth] = float("-inf")
    if top_p is not None and top_p < 1.0:
        ordered, order = torch.sort(logits, dim=-1, descending=True)
        probabilities = torch.softmax(ordered, dim=-1)
        mass_before = probabilities.cumsum(dim=-1) - probabilities
        ordered[mass_before >= top_p] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, ordered)
    return logits


def sample_token(
    logits: Tensor, sampling: SamplingConfig, generator: torch.Generator | None = None
) -> int:
    """Draw one token id from a 1-D logit vector (on the CPU, for reproducibility)."""
    logits = logits.detach().float().cpu()
    if not torch.isfinite(logits).any():
        raise ValueError("no token has a finite logit")
    if sampling.temperature == 0.0:
        return int(torch.argmax(logits).item())
    filtered = filter_logits(logits / sampling.temperature, sampling.top_k, sampling.top_p)
    probabilities = torch.softmax(filtered, dim=-1)
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


class Decoder:
    """Incremental next-token logits for one sequence, with or without the cache.

    Both modes expose the same interface so that sampling code, the constrained
    decoder and the benchmark cannot drift apart. When the context is full the
    cached mode re-primes from the most recent half block, and the uncached mode
    slides its window by one token; the two therefore only agree inside one block.
    """

    def __init__(self, model: GPT, prompt_ids: Sequence[int], use_cache: bool = True) -> None:
        if not prompt_ids:
            raise ValueError("generation needs at least one prompt token")
        self.model = model
        self.use_cache = use_cache
        self.block_size = model.config.block_size
        self.device = next(model.parameters()).device
        self.ids: list[int] = list(prompt_ids)[-self.block_size :]
        self._cache = model.new_cache() if use_cache else None
        self._pending: list[int] = list(self.ids)

    @torch.no_grad()
    def logits(self) -> Tensor:
        """Logits for the token that follows everything appended so far."""
        if self._cache is None:
            window = torch.tensor([self.ids[-self.block_size :]], device=self.device)
            out: Tensor = self.model(window)[0, -1]
            return out
        if self._cache.length + len(self._pending) > self.block_size:
            keep = self.ids[-(self.block_size // 2) :]
            self._cache = self.model.new_cache()
            self._pending = list(keep)
        new = torch.tensor([self._pending], device=self.device)
        self._pending = []
        cached_out: Tensor = self.model(new, cache=self._cache)[0, -1]
        return cached_out

    def append(self, token_id: int) -> None:
        self.ids.append(token_id)
        self._pending.append(token_id)


@torch.no_grad()
def generate(
    model: GPT,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    sampling: SamplingConfig = GREEDY,
    use_cache: bool = True,
    stop_ids: Collection[int] = (),
    generator: torch.Generator | None = None,
) -> list[int]:
    """Return the newly generated token ids (a stop token is consumed, not returned)."""
    was_training = model.training
    model.eval()
    decoder = Decoder(model, prompt_ids, use_cache)
    produced: list[int] = []
    try:
        for _ in range(max_new_tokens):
            token = sample_token(decoder.logits(), sampling, generator)
            if token in stop_ids:
                break
            produced.append(token)
            decoder.append(token)
    finally:
        model.train(was_training)
    return produced


@dataclass(frozen=True)
class CacheBenchmark:
    prompt_tokens: int
    new_tokens: int
    repeats: int
    cached_tokens_per_s: float
    uncached_tokens_per_s: float
    speedup: float
    same_output: bool


def benchmark_kv_cache(
    model: GPT, prompt_ids: Sequence[int], new_tokens: int, repeats: int = 3
) -> CacheBenchmark:
    """Median greedy-decoding throughput with and without the cache.

    One untimed warm-up generation comes first, and the two modes alternate
    inside every repeat, so a change in machine load hits both alike.
    """
    generate(model, prompt_ids, new_tokens, GREEDY)
    rates: dict[bool, list[float]] = {True: [], False: []}
    outputs: dict[bool, list[int]] = {True: [], False: []}
    for _ in range(repeats):
        for use_cache in (True, False):
            started = time.perf_counter()
            outputs[use_cache] = generate(
                model, prompt_ids, new_tokens, GREEDY, use_cache=use_cache
            )
            rates[use_cache].append(len(outputs[use_cache]) / (time.perf_counter() - started))
    cached_rate, uncached_rate = (sorted(rates[mode])[repeats // 2] for mode in (True, False))
    cached_output, uncached_output = outputs[True], outputs[False]
    return CacheBenchmark(
        prompt_tokens=len(prompt_ids),
        new_tokens=new_tokens,
        repeats=repeats,
        cached_tokens_per_s=cached_rate,
        uncached_tokens_per_s=uncached_rate,
        speedup=cached_rate / uncached_rate,
        same_output=cached_output == uncached_output,
    )
