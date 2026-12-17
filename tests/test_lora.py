import pytest
import torch
from torch import nn

from scratchgpt.config import ModelConfig, TrainConfig
from scratchgpt.data import ExampleDataset
from scratchgpt.lora import (
    GPT_TARGETS,
    LoRALinear,
    apply_lora,
    count_lora_parameters,
    load_lora_state_dict,
    lora_state_dict,
    merge_lora,
    strip_lora,
    unmerge_lora,
)
from scratchgpt.model import GPT
from scratchgpt.train import Trainer, param_groups


def _randomise_adapters(model: nn.Module) -> None:
    """`B` starts at zero; give it values so that the adapters change the output."""
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_b" in name:
                parameter.normal_(std=0.2)


def _gpt(dtype: torch.dtype = torch.float32) -> GPT:
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=61, block_size=16, n_layer=2, n_head=2, d_model=32)
    return GPT(config).to(dtype).eval()


def test_fresh_adapter_is_the_identity() -> None:
    model = _gpt()
    idx = torch.randint(0, 61, (2, 16))
    before = model(idx)
    wrapped = apply_lora(model, rank=4, alpha=8.0)
    assert len(wrapped) == 2 * 4
    assert torch.equal(model(idx), before)


def test_merge_is_exactly_equivalent_in_double_precision() -> None:
    model = _gpt(torch.float64)
    idx = torch.randint(0, 61, (2, 16))
    base = model(idx)
    apply_lora(model, rank=4, alpha=8.0)
    _randomise_adapters(model)
    adapted = model(idx)
    assert not torch.allclose(adapted, base, atol=1e-3)
    merge_lora(model)
    assert torch.allclose(model(idx), adapted, atol=1e-12, rtol=0)
    unmerge_lora(model)
    assert torch.allclose(model(idx), adapted, atol=1e-12, rtol=0)


def test_merge_and_unmerge_in_single_precision() -> None:
    model = _gpt()
    idx = torch.randint(0, 61, (2, 16))
    apply_lora(model, rank=4, alpha=8.0)
    _randomise_adapters(model)
    adapted = model(idx)
    original = model.blocks[0].mlp.fc.base.weight.clone()  # type: ignore[union-attr, operator]
    merge_lora(model)
    assert torch.allclose(model(idx), adapted, atol=1e-5)
    merge_lora(model)
    assert torch.allclose(model(idx), adapted, atol=1e-5), (
        "merging twice must not double the update"
    )
    unmerge_lora(model)
    restored = model.blocks[0].mlp.fc.base.weight  # type: ignore[union-attr]
    assert torch.allclose(restored, original, atol=1e-6)  # type: ignore[arg-type]
    assert torch.allclose(model(idx), adapted, atol=1e-5)


def test_single_layer_delta_matches_the_definition() -> None:
    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(6, 5), rank=2, alpha=6.0)
    with torch.no_grad():
        layer.lora_b.normal_()
    x = torch.randn(3, 6)
    expected = layer.base(x) + x @ (layer.lora_b @ layer.lora_a).T * 3.0
    assert torch.allclose(layer(x), expected, atol=1e-6)
    assert layer.delta().shape == (5, 6)
    assert torch.linalg.matrix_rank(layer.delta()) <= 2
    with pytest.raises(ValueError, match="rank"):
        LoRALinear(nn.Linear(2, 2), rank=0, alpha=1.0)


def test_only_adapters_are_trainable_and_the_head_is_untouched() -> None:
    model = _gpt()
    apply_lora(model, rank=4, alpha=8.0)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    assert isinstance(model.lm_head, nn.Linear) and model.lm_head.weight is model.tok_emb.weight
    expected = 2 * (4 * (32 + 96) + 4 * (32 + 32) + 4 * (32 + 128) + 4 * (128 + 32))
    assert count_lora_parameters(model) == expected
    groups = param_groups(model, 0.1)
    assert sum(p.numel() for g in groups for p in g["params"]) == expected  # type: ignore[attr-defined]


def test_training_changes_adapters_and_nothing_else() -> None:
    model = _gpt()
    apply_lora(model, rank=4, alpha=8.0)
    frozen_before = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    examples = [([1, 2, 3, 4, 5, 6], [-100, -100, 3, 4, 5, 6])] * 4
    data = ExampleDataset(examples, block_size=16, pad_id=0)
    config = TrainConfig(max_steps=30, batch_size=4, warmup_steps=2, learning_rate=1e-2,
                         eval_interval=0, num_threads=1)  # fmt: skip
    trainer = Trainer(model, data, None, config)
    first = trainer.train_step()[0]
    summary = trainer.fit()
    assert summary.train_loss < first
    for name, parameter in model.named_parameters():
        if name in frozen_before:
            assert torch.equal(parameter, frozen_before[name]), name
    assert all(v.abs().sum() > 0 for k, v in lora_state_dict(model).items() if "lora_b" in k)


def test_adapter_state_round_trip_and_strip() -> None:
    source = _gpt()
    apply_lora(source, rank=4, alpha=8.0)
    _randomise_adapters(source)
    idx = torch.randint(0, 61, (2, 16))
    adapted = source(idx)
    state = lora_state_dict(source)
    assert len(state) == 16 and all("lora_" in key for key in state)

    target = _gpt()
    apply_lora(target, rank=4, alpha=8.0)
    load_lora_state_dict(target, state)
    assert torch.allclose(target(idx), adapted, atol=1e-6)

    strip_lora(target)
    assert not any(isinstance(m, LoRALinear) for m in target.modules())
    assert target.state_dict().keys() == _gpt().state_dict().keys()
    assert all(p.requires_grad for p in target.parameters())
    assert torch.allclose(target(idx), adapted, atol=1e-5)

    mismatched = _gpt()
    apply_lora(mismatched, rank=4, alpha=8.0, targets=[r"blocks\.0\.mlp\.fc"])
    with pytest.raises(ValueError, match="adapter mismatch"):
        load_lora_state_dict(mismatched, state)


def test_target_patterns_must_match_something() -> None:
    assert GPT_TARGETS
    with pytest.raises(ValueError, match="no linear layer"):
        apply_lora(_gpt(), rank=2, alpha=2.0, targets=[r"decoder\..*"])
