import math
from itertools import pairwise

import pytest
import torch

from scratchgpt.config import ModelConfig, TrainConfig
from scratchgpt.model import GPT
from scratchgpt.train import lr_at, param_groups


def test_schedule_warms_up_then_decays_to_the_floor() -> None:
    config = TrainConfig(max_steps=100, warmup_steps=10, learning_rate=1.0, min_lr_ratio=0.1)
    rates = [lr_at(step, config) for step in range(100)]
    assert rates[0] == pytest.approx(0.1)
    assert rates[9] == pytest.approx(1.0)
    assert all(b > a for a, b in pairwise(rates[:10]))
    assert all(b < a for a, b in pairwise(rates[10:]))
    assert rates[10] == pytest.approx(1.0)
    midpoint = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 45 / 90))
    assert rates[55] == pytest.approx(midpoint)
    assert lr_at(100, config) == pytest.approx(0.1)
    assert lr_at(10_000, config) == pytest.approx(0.1)


def test_schedule_without_warmup() -> None:
    config = TrainConfig(max_steps=10, warmup_steps=0, learning_rate=2.0, min_lr_ratio=0.0)
    assert lr_at(0, config) == pytest.approx(2.0)
    assert lr_at(10, config) == pytest.approx(0.0)


def test_parameter_groups_decay_matrices_only() -> None:
    model = GPT(ModelConfig(vocab_size=50, block_size=8, n_layer=2, n_head=2, d_model=16,
                            pos="learned", norm="layernorm"))  # fmt: skip
    groups = param_groups(model, weight_decay=0.1)
    decay, no_decay = groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])  # type: ignore[attr-defined]
    assert all(p.dim() < 2 for p in no_decay["params"])  # type: ignore[attr-defined]
    grouped = sum(p.numel() for g in groups for p in g["params"])  # type: ignore[attr-defined]
    assert grouped == model.num_parameters()
    identities = [id(p) for g in groups for p in g["params"]]  # type: ignore[attr-defined]
    assert len(identities) == len(set(identities))


def test_parameter_groups_skip_frozen_parameters() -> None:
    model = GPT(ModelConfig(vocab_size=50, block_size=8, n_layer=1, n_head=2, d_model=16))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.blocks[0].mlp.fc.weight.requires_grad_(True)
    groups = param_groups(model, 0.1)
    assert len(groups) == 1
    assert groups[0]["params"][0] is model.blocks[0].mlp.fc.weight  # type: ignore[index]
    torch.optim.AdamW(groups)


def test_train_config_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        TrainConfig(max_steps=0)
    with pytest.raises(ValueError, match="min_lr_ratio"):
        TrainConfig(min_lr_ratio=1.5)
    config = TrainConfig(max_steps=5)
    assert TrainConfig.from_dict({**config.to_dict(), "extra": True}) == config
