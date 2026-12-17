import math

import pytest
import torch

from scratchgpt.config import ModelConfig
from scratchgpt.model import GPT, RMSNorm, apply_rope, rope_tables

VARIANTS = [("rotary", "rmsnorm"), ("learned", "rmsnorm"), ("rotary", "layernorm")]


def _model(pos: str = "rotary", norm: str = "rmsnorm", **overrides: int) -> GPT:
    torch.manual_seed(0)
    settings = {"vocab_size": 97, "block_size": 24, "n_layer": 2, "n_head": 2, "d_model": 32}
    settings.update(overrides)
    return GPT(ModelConfig(pos=pos, norm=norm, **settings)).eval()  # type: ignore[arg-type]


@pytest.mark.parametrize(("pos", "norm"), VARIANTS)
def test_logit_shape(pos: str, norm: str) -> None:
    model = _model(pos, norm)
    idx = torch.randint(0, 97, (3, 17))
    assert model(idx).shape == (3, 17, 97)


@pytest.mark.parametrize(("pos", "norm"), VARIANTS)
def test_causal_masking_no_future_leakage(pos: str, norm: str) -> None:
    """Changing a token must leave the logits at every earlier position untouched."""
    model = _model(pos, norm)
    idx = torch.randint(0, 97, (2, 20))
    base = model(idx)
    for position in (1, 7, 19):
        changed = idx.clone()
        changed[:, position] = (changed[:, position] + 1) % 97
        logits = model(changed)
        assert torch.equal(logits[:, :position], base[:, :position])
        assert not torch.allclose(logits[:, position], base[:, position])


def test_gradient_does_not_flow_from_past_loss_to_future_inputs() -> None:
    model = _model()
    embedded = model.tok_emb(torch.randint(0, 97, (1, 12))).detach().requires_grad_(True)
    hidden = embedded
    for block in model.blocks:
        hidden, _ = block(hidden, None, 0)
    hidden[0, 4].sum().backward()
    assert embedded.grad is not None
    assert embedded.grad[0, 5:].abs().max() == 0
    assert embedded.grad[0, :5].abs().max() > 0


@pytest.mark.parametrize(("pos", "norm"), VARIANTS)
def test_cached_logits_equal_uncached(pos: str, norm: str) -> None:
    model = _model(pos, norm)
    idx = torch.randint(0, 97, (2, 24))
    full = model(idx)
    cache = model.new_cache()
    pieces = [model(idx[:, :5], cache=cache)]
    pieces.extend(model(idx[:, t : t + 1], cache=cache) for t in range(5, 20))
    pieces.append(model(idx[:, 20:], cache=cache))
    assert cache.length == 24
    assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-5, rtol=1e-5)


def test_weight_tying_and_parameter_count() -> None:
    tied = _model()
    assert tied.lm_head.weight is tied.tok_emb.weight
    untied = GPT(ModelConfig(vocab_size=97, block_size=24, n_layer=2, n_head=2, d_model=32,
                             tie_weights=False))  # fmt: skip
    assert untied.num_parameters() - tied.num_parameters() == 97 * 32
    per_block = 3 * 32 * 32 + 32 * 32 + 2 * 4 * 32 * 32 + 2 * 32
    assert tied.num_parameters() == 97 * 32 + 2 * per_block + 32


def test_learned_positions_add_a_table() -> None:
    assert _model("learned").num_parameters() - _model("rotary").num_parameters() == 24 * 32


def test_initial_loss_is_near_uniform() -> None:
    model = _model()
    idx, targets = torch.randint(0, 97, (8, 24)), torch.randint(0, 97, (8, 24))
    assert abs(model.loss(idx, targets).item() - math.log(97)) < 0.3


def test_loss_ignores_masked_targets() -> None:
    model = _model()
    idx = torch.randint(0, 97, (2, 10))
    targets = idx.clone()
    targets[:, :5] = -100
    partial = model.loss(idx, targets)
    logits = model(idx)[:, 5:]
    expected = torch.nn.functional.cross_entropy(logits.reshape(-1, 97), idx[:, 5:].reshape(-1))
    assert torch.allclose(partial, expected, atol=1e-6)


def test_block_size_is_enforced() -> None:
    model = _model()
    with pytest.raises(ValueError, match="block_size"):
        model(torch.zeros((1, 25), dtype=torch.long))
    cache = model.new_cache()
    model(torch.zeros((1, 24), dtype=torch.long), cache=cache)
    with pytest.raises(ValueError, match="block_size"):
        model(torch.zeros((1, 1), dtype=torch.long), cache=cache)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(vocab_size=10, d_model=30, n_head=4)
    with pytest.raises(ValueError, match="even head"):
        ModelConfig(vocab_size=10, d_model=30, n_head=2, pos="rotary")
    with pytest.raises(ValueError, match="position"):
        ModelConfig(vocab_size=10, pos="sinusoidal")  # type: ignore[arg-type]
    config = ModelConfig(vocab_size=10)
    assert ModelConfig.from_dict({**config.to_dict(), "unknown": 1}) == config


def test_rmsnorm_matches_definition() -> None:
    norm = RMSNorm(8)
    x = torch.randn(3, 5, 8)
    expected = x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    assert torch.allclose(norm(x), expected, atol=1e-6)
    assert torch.allclose(norm(x * 10.0), norm(x), atol=1e-4)


def test_rope_preserves_norm_and_encodes_relative_position() -> None:
    cos, sin = rope_tables(16, 64)
    q, k = torch.randn(16), torch.randn(16)
    rotated = apply_rope(q.expand(64, 16), cos, sin)
    assert torch.allclose(rotated.norm(dim=-1), q.norm().expand(64), atol=1e-5)
    keys = apply_rope(k.expand(64, 16), cos, sin)
    # The score between positions m and n depends only on m - n.
    assert torch.allclose(rotated[10] @ keys[3], rotated[40] @ keys[33], atol=1e-4)
    assert not torch.allclose(rotated[10] @ keys[3], rotated[10] @ keys[4], atol=1e-4)
    assert torch.allclose(rotated[0], q, atol=1e-6)


def test_rope_rejects_odd_dimension() -> None:
    with pytest.raises(ValueError, match="even"):
        rope_tables(15, 8)


def test_rotary_attention_is_shift_invariant() -> None:
    """Rotary attention over a window gives the same output wherever the window starts."""
    model = _model("rotary")
    attention = model.blocks[0].attn
    x = torch.randn(1, 6, 32)
    at_zero, _ = attention(x, None, 0)
    at_five, _ = attention(x, None, 5)
    assert torch.allclose(at_zero, at_five, atol=1e-5)
