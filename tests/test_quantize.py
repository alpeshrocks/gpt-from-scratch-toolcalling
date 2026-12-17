from pathlib import Path

import pytest
import torch

from scratchgpt.model import GPT
from scratchgpt.quantize import (
    dequantize_tensor,
    float_nbytes,
    load_quantized,
    quantize_model,
    quantize_tensor,
    save_quantized,
)


def _matrix(rows: int = 12, cols: int = 33) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(rows, cols) * torch.linspace(0.1, 3.0, rows)[:, None]


@pytest.mark.parametrize(("bits", "levels"), [(8, 256), (4, 16)])
def test_error_is_bounded_by_half_a_step(bits: int, levels: int) -> None:
    weight = _matrix()
    quantized = quantize_tensor(weight, bits)
    restored = dequantize_tensor(quantized)
    step = (weight.max(dim=1).values - weight.min(dim=1).values) / (levels - 1)
    assert restored.shape == weight.shape
    assert ((restored - weight).abs().max(dim=1).values <= step / 2 + 1e-6).all()
    assert torch.allclose(restored.min(dim=1).values, weight.min(dim=1).values, atol=1e-6)
    assert torch.allclose(restored.max(dim=1).values, weight.max(dim=1).values, atol=1e-5)


def test_eight_bits_beat_four_bits() -> None:
    weight = _matrix()
    error8 = (dequantize_tensor(quantize_tensor(weight, 8)) - weight).pow(2).mean()
    error4 = (dequantize_tensor(quantize_tensor(weight, 4)) - weight).pow(2).mean()
    assert error8 < error4 / 100


def test_clip_search_never_increases_row_error() -> None:
    weight = _matrix(16, 257)
    weight[:, 0] *= 8.0
    plain = (dequantize_tensor(quantize_tensor(weight, 4)) - weight).pow(2).sum(dim=1)
    clipped = (dequantize_tensor(quantize_tensor(weight, 4, clip_search=True)) - weight).pow(2)
    assert (clipped.sum(dim=1) <= plain + 1e-6).all()
    assert clipped.sum() < plain.sum()


def test_storage_layout() -> None:
    weight = _matrix(12, 33)
    eight, four = quantize_tensor(weight, 8), quantize_tensor(weight, 4)
    assert eight.codes.dtype == torch.uint8 and eight.codes.numel() == 12 * 33
    assert four.codes.numel() == (12 * 33 + 1) // 2
    assert eight.nbytes() == 12 * 33 + 12 * 8
    assert four.nbytes() == 198 + 12 * 8
    assert int(dequantize_tensor(four).numel()) == 12 * 33


def test_constant_rows_and_invalid_arguments() -> None:
    weight = torch.full((2, 5), 0.25)
    assert torch.allclose(dequantize_tensor(quantize_tensor(weight, 4)), weight)
    with pytest.raises(ValueError, match="4-bit and 8-bit"):
        quantize_tensor(weight, 2)
    with pytest.raises(ValueError, match="matrices"):
        quantize_tensor(torch.zeros(3), 8)


def test_model_quantisation_keeps_the_tie_and_the_shape(tiny_model: GPT) -> None:
    quantized = quantize_model(tiny_model, 8)
    assert quantized.aliases == {"lm_head.weight": "tok_emb.weight"}
    assert "lm_head.weight" not in quantized.matrices
    assert all(tensor.dim() == 1 for tensor in quantized.floats.values())
    restored = GPT(tiny_model.config)
    restored.load_state_dict(quantized.state_dict())
    restored.eval()
    idx = torch.randint(0, tiny_model.config.vocab_size, (2, 20))
    drift8 = (restored(idx) - tiny_model(idx)).abs().max()
    four = GPT(tiny_model.config)
    four.load_state_dict(quantize_model(tiny_model, 4).state_dict())
    drift4 = (four.eval()(idx) - tiny_model(idx)).abs().max()
    assert drift8 < 0.05
    assert drift8 < drift4


def test_sizes_shrink_as_expected(tiny_model: GPT, tmp_path: Path) -> None:
    full = float_nbytes(tiny_model)
    assert full == tiny_model.num_parameters() * 4
    eight, four = quantize_model(tiny_model, 8), quantize_model(tiny_model, 4)
    assert 3.0 < full / eight.nbytes() < 4.0
    assert 5.0 < full / four.nbytes() < 8.0
    size8 = save_quantized(eight, tmp_path / "q8.pt")
    size4 = save_quantized(four, tmp_path / "q4.pt")
    assert size4 < size8 < full
    loaded = load_quantized(tmp_path / "q4.pt")
    assert loaded.bits == 4 and loaded.aliases == four.aliases
    for name, tensor in four.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor), name
