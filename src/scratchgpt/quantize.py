"""Post-training weight quantisation to 8 and 4 bits, written by hand.

Every weight matrix is quantised row by row (one row per output channel, or per
token for the embedding) with a uniform affine grid: `w ~= offset + scale * q`.
Rows get their own range because the spread of weights differs a lot between
channels. Normalisation gains stay in float32; they are a negligible share of
the parameters and are sensitive.

Inference still runs in float32: the integers are expanded when the model is
loaded. What quantisation buys here is storage, and what it costs is the
validation loss. A real speed-up would need integer kernels, which is out of
scope for a by-hand implementation.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from scratchgpt.model.gpt import GPT

_CLIP_GRID = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)


@dataclass(frozen=True)
class QuantizedTensor:
    """Integer codes with a per-row scale and offset.

    For 4 bits the codes are packed two to a byte in `codes`; `shape` recovers
    the matrix.
    """

    codes: Tensor
    scale: Tensor
    offset: Tensor
    bits: int
    shape: tuple[int, int]

    def nbytes(self) -> int:
        return int(
            self.codes.numel() * self.codes.element_size()
            + self.scale.numel() * self.scale.element_size()
            + self.offset.numel() * self.offset.element_size()
        )


def _affine(
    weight: Tensor, low: Tensor, high: Tensor, levels: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Quantise rows of `weight` onto `levels` steps spanning `[low, high]`.

    Returns `(codes, scale, offset)`; values outside the span are clipped.
    """
    scale = ((high - low) / (levels - 1)).clamp_min(1e-12)
    codes = torch.clamp(torch.round((weight - low) / scale), 0, levels - 1)
    return codes, scale, low


def _reconstruct(codes: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
    return offset + codes * scale


def quantize_tensor(weight: Tensor, bits: int, clip_search: bool = False) -> QuantizedTensor:
    """Quantise a 2-D float tensor.

    With `clip_search`, each row tries a small grid of clipping ratios and keeps
    the one with the lowest squared reconstruction error: at 4 bits, giving up a
    few outliers buys a finer grid for everything else.
    """
    if bits not in (4, 8):
        raise ValueError("only 4-bit and 8-bit quantisation are implemented")
    if weight.dim() != 2:
        raise ValueError("only matrices are quantised")
    weight = weight.detach().float().cpu()
    levels = 2**bits
    low = weight.min(dim=1, keepdim=True).values
    high = weight.max(dim=1, keepdim=True).values
    codes, scale, offset = _affine(weight, low, high, levels)
    if clip_search:
        best_error = (_reconstruct(codes, scale, offset) - weight).pow(2).sum(dim=1, keepdim=True)
        for ratio in _CLIP_GRID[1:]:
            trial = _affine(weight, low * ratio, high * ratio, levels)
            error = (_reconstruct(*trial) - weight).pow(2).sum(dim=1, keepdim=True)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            codes = torch.where(better, trial[0], codes)
            scale = torch.where(better, trial[1], scale)
            offset = torch.where(better, trial[2], offset)
    stored = codes.to(torch.uint8)
    if bits == 4:
        stored = _pack_nibbles(stored)
    rows, cols = weight.shape
    return QuantizedTensor(stored, scale.squeeze(1), offset.squeeze(1), bits, (rows, cols))


def dequantize_tensor(quantized: QuantizedTensor) -> Tensor:
    codes = quantized.codes
    if quantized.bits == 4:
        codes = _unpack_nibbles(codes, quantized.shape[0] * quantized.shape[1])
    codes = codes.view(quantized.shape).float()
    return _reconstruct(codes, quantized.scale[:, None], quantized.offset[:, None])


def _pack_nibbles(codes: Tensor) -> Tensor:
    flat = codes.flatten()
    if flat.numel() % 2:
        flat = torch.cat((flat, flat.new_zeros(1)))
    return (flat[0::2] << 4) | flat[1::2]


def _unpack_nibbles(packed: Tensor, count: int) -> Tensor:
    return torch.stack((packed >> 4, packed & 0x0F), dim=1).flatten()[:count]


@dataclass(frozen=True)
class QuantizedModel:
    """A quantised state dict: matrices as integers, everything else in float32."""

    matrices: dict[str, QuantizedTensor]
    floats: dict[str, Tensor]
    aliases: dict[str, str]
    bits: int

    def nbytes(self) -> int:
        """Bytes of weight storage (codes, scales, offsets and float leftovers)."""
        total = sum(q.nbytes() for q in self.matrices.values())
        return total + sum(int(t.numel() * t.element_size()) for t in self.floats.values())

    def state_dict(self) -> dict[str, Tensor]:
        """Expand to a float32 state dict that `GPT.load_state_dict` accepts."""
        state = {name: dequantize_tensor(q) for name, q in self.matrices.items()}
        state.update({name: tensor.clone() for name, tensor in self.floats.items()})
        for alias, source in self.aliases.items():
            state[alias] = state[source]
        return state


def quantize_model(model: GPT, bits: int, clip_search: bool = False) -> QuantizedModel:
    """Quantise every weight matrix of the model; a tied matrix is stored once."""
    matrices: dict[str, QuantizedTensor] = {}
    floats: dict[str, Tensor] = {}
    aliases: dict[str, str] = {}
    seen: dict[int, str] = {}
    for name, tensor in model.state_dict().items():
        identity = tensor.data_ptr()
        if identity in seen:
            aliases[name] = seen[identity]
            continue
        seen[identity] = name
        if tensor.dim() == 2:
            matrices[name] = quantize_tensor(tensor, bits, clip_search)
        else:
            floats[name] = tensor.detach().float().cpu().clone()
    return QuantizedModel(matrices, floats, aliases, bits)


def float_nbytes(model: GPT) -> int:
    """Bytes of the float32 weights, counting a tied matrix once."""
    return sum(int(p.numel() * p.element_size()) for p in model.parameters())


def save_quantized(quantized: QuantizedModel, path: Path) -> int:
    """Write a quantised model to disk and return the file size in bytes."""
    payload = {
        "bits": quantized.bits,
        "aliases": quantized.aliases,
        "floats": quantized.floats,
        "matrices": {
            name: {
                "codes": q.codes,
                "scale": q.scale,
                "offset": q.offset,
                "bits": q.bits,
                "shape": list(q.shape),
            }
            for name, q in quantized.matrices.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path.stat().st_size


def load_quantized(path: Path) -> QuantizedModel:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    matrices = {
        name: QuantizedTensor(
            entry["codes"],
            entry["scale"],
            entry["offset"],
            int(entry["bits"]),
            (int(entry["shape"][0]), int(entry["shape"][1])),
        )
        for name, entry in payload["matrices"].items()
    }
    return QuantizedModel(matrices, payload["floats"], payload["aliases"], int(payload["bits"]))
