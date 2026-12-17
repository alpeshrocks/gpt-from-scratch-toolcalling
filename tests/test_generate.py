import pytest
import torch

from scratchgpt.generate import (
    GREEDY,
    Decoder,
    SamplingConfig,
    benchmark_kv_cache,
    filter_logits,
    generate,
    sample_token,
)
from scratchgpt.model import GPT


def test_top_k_keeps_the_k_largest() -> None:
    logits = torch.tensor([1.0, 5.0, 3.0, 4.0, 2.0])
    kept = filter_logits(logits, top_k=2, top_p=None)
    assert torch.isfinite(kept).tolist() == [False, True, False, True, False]
    assert torch.equal(filter_logits(logits, top_k=10, top_p=None), logits)


def test_top_p_keeps_the_smallest_nucleus() -> None:
    logits = torch.log(torch.tensor([0.5, 0.3, 0.15, 0.05]))
    assert torch.isfinite(filter_logits(logits, None, 0.5)).tolist() == [True, False, False, False]
    assert torch.isfinite(filter_logits(logits, None, 0.6)).tolist() == [True, True, False, False]
    assert torch.isfinite(filter_logits(logits, None, 0.81)).tolist() == [True, True, True, False]
    assert torch.equal(filter_logits(logits, None, 1.0), logits)


def test_top_p_keeps_the_most_likely_token_even_for_tiny_p() -> None:
    logits = torch.tensor([0.1, 0.2, 0.3])
    assert torch.isfinite(filter_logits(logits, None, 1e-6)).tolist() == [False, False, True]


def test_filter_works_on_batches_and_does_not_mutate() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    original = logits.clone()
    kept = filter_logits(logits, top_k=1, top_p=None)
    assert torch.equal(logits, original)
    assert torch.isfinite(kept).tolist() == [[False, False, True], [True, False, False]]


def test_greedy_is_argmax_and_temperature_sharpens() -> None:
    logits = torch.tensor([0.0, 1.0, 0.5])
    assert sample_token(logits, GREEDY) == 1
    generator = torch.Generator().manual_seed(0)
    cold = [sample_token(logits, SamplingConfig(temperature=0.05), generator) for _ in range(50)]
    assert set(cold) == {1}
    hot = [sample_token(logits, SamplingConfig(temperature=5.0), generator) for _ in range(200)]
    assert set(hot) == {0, 1, 2}


def test_sampling_respects_filters_and_seed() -> None:
    logits = torch.tensor([2.0, 1.9, -1.0, -2.0])
    config = SamplingConfig(temperature=1.0, top_k=2)
    draws = [sample_token(logits, config, torch.Generator().manual_seed(s)) for s in range(40)]
    assert set(draws) == {0, 1}
    again = [sample_token(logits, config, torch.Generator().manual_seed(s)) for s in range(40)]
    assert draws == again


def test_sampling_config_validation() -> None:
    with pytest.raises(ValueError, match="temperature"):
        SamplingConfig(temperature=-1.0)
    with pytest.raises(ValueError, match="top_k"):
        SamplingConfig(top_k=0)
    with pytest.raises(ValueError, match="top_p"):
        SamplingConfig(top_p=0.0)
    with pytest.raises(ValueError, match="finite"):
        sample_token(torch.full((4,), float("-inf")), GREEDY)


def test_cached_and_uncached_generation_agree(tiny_model: GPT) -> None:
    prompt = [5, 9, 2, 44]
    cached = generate(tiny_model, prompt, 60, GREEDY, use_cache=True)
    uncached = generate(tiny_model, prompt, 60, GREEDY, use_cache=False)
    assert cached == uncached
    assert len(cached) == 60


def test_cached_and_uncached_logits_agree_step_by_step(tiny_model: GPT) -> None:
    with_cache = Decoder(tiny_model, [1, 2, 3], use_cache=True)
    without = Decoder(tiny_model, [1, 2, 3], use_cache=False)
    for token in (7, 8, 9, 10, 11, 12):
        assert torch.allclose(with_cache.logits(), without.logits(), atol=1e-5)
        with_cache.append(token)
        without.append(token)


def test_sampled_generation_is_seeded(tiny_model: GPT) -> None:
    config = SamplingConfig(temperature=1.0, top_k=50, top_p=0.95)
    first = generate(tiny_model, [3], 20, config, generator=torch.Generator().manual_seed(4))
    second = generate(tiny_model, [3], 20, config, generator=torch.Generator().manual_seed(4))
    third = generate(tiny_model, [3], 20, config, generator=torch.Generator().manual_seed(5))
    assert first == second
    assert first != third


def test_stop_token_ends_generation_and_is_not_returned(tiny_model: GPT) -> None:
    free = generate(tiny_model, [3], 10, GREEDY)
    stopped = generate(tiny_model, [3], 10, GREEDY, stop_ids={free[4]})
    assert stopped == free[: free.index(free[4])]


def test_generation_continues_past_the_context_window(tiny_model: GPT) -> None:
    block = tiny_model.config.block_size
    for use_cache in (True, False):
        output = generate(tiny_model, [1, 2, 3], block + 20, GREEDY, use_cache=use_cache)
        assert len(output) == block + 20


def test_generation_restores_training_mode_and_needs_a_prompt(tiny_model: GPT) -> None:
    tiny_model.train()
    generate(tiny_model, [1], 2)
    assert tiny_model.training
    with pytest.raises(ValueError, match="prompt"):
        generate(tiny_model, [], 2)


def test_benchmark_reports_identical_output(tiny_model: GPT) -> None:
    result = benchmark_kv_cache(tiny_model, [1, 2, 3, 4], new_tokens=40, repeats=1)
    assert result.same_output
    assert result.cached_tokens_per_s > 0 and result.uncached_tokens_per_s > 0
    assert result.speedup == pytest.approx(
        result.cached_tokens_per_s / result.uncached_tokens_per_s
    )
