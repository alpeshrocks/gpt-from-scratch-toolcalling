"""Optional key-value cache compression hooks for causal self-attention.

These hooks let external compression experiments (such as sliding-window eviction
or simulated quantization) run directly inside `scratchgpt` without adding any
cross-repository imports.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor


@runtime_checkable
class KVCompressHook(Protocol):
    """Compresses cached keys and values after each attention step."""

    def compress(
        self,
        keys: Tensor,
        values: Tensor,
        attn_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return compressed `(keys, values)` with the same `[B, H, T', head_dim]` rank."""
        ...


@dataclass(frozen=True)
class SlidingWindowHook:
    """Retains only the most recent `window_size` tokens in the KV cache."""

    window_size: int

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError(f"window_size must be at least 1, got {self.window_size}")

    def compress(
        self,
        keys: Tensor,
        values: Tensor,
        attn_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Slice `keys` and `values` down to the last `window_size` positions."""
        del attn_weights
        if keys.shape[2] <= self.window_size:
            return keys, values
        return (
            keys[:, :, -self.window_size :, :],
            values[:, :, -self.window_size :, :],
        )


@dataclass(frozen=True)
class UniformQuantKVHook:
    """Asymmetric uniform fake-quantization hook for measuring KV cache drift.

    Quantizes keys and values onto `2**bits` levels and immediately dequantizes
    them back to the input dtype so downstream attention sees the quantization
    error without requiring custom integer kernels.
    """

    bits: int = 8
    per_channel: bool = False

    def __post_init__(self) -> None:
        if not 2 <= self.bits <= 8:
            raise ValueError(f"bits must be between 2 and 8, got {self.bits}")

    def _simulate(self, tensor: Tensor) -> Tensor:
        if tensor.numel() == 0:
            return tensor
        work = tensor.float()
        levels = 2**self.bits
        if self.per_channel:
            # Reduce along the sequence dimension so each (batch, head, channel)
            # keeps its own affine range across cached tokens.
            low = work.amin(dim=-2, keepdim=True)
            high = work.amax(dim=-2, keepdim=True)
        else:
            low = work.amin()
            high = work.amax()
        scale = ((high - low) / (levels - 1)).clamp_min(1e-12)
        codes = torch.clamp(torch.round((work - low) / scale), 0, levels - 1)
        result: Tensor = (low + codes * scale).to(tensor.dtype)
        return result

    def compress(
        self,
        keys: Tensor,
        values: Tensor,
        attn_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return dequantized `(keys, values)` simulated at `self.bits` precision."""
        del attn_weights
        return self._simulate(keys), self._simulate(values)
