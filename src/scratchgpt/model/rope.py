"""Rotary position embeddings (Su et al., 2021), written out by hand.

Each pair of channels in a query or key is treated as a point in the plane and
rotated by an angle proportional to the token position. The dot product of a
rotated query at position m and a rotated key at position n then depends only on
m - n, so attention sees relative positions without any learned position table.
"""

import torch
from torch import Tensor


def rope_tables(head_dim: int, max_positions: int, base: float = 10_000.0) -> tuple[Tensor, Tensor]:
    """Cosine and sine tables of shape `[max_positions, head_dim // 2]`."""
    if head_dim % 2 != 0:
        raise ValueError("rotary embeddings need an even head dimension")
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    inverse_frequency = 1.0 / (base**exponents)
    positions = torch.arange(max_positions, dtype=torch.float32)
    angles = torch.outer(positions, inverse_frequency)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate `x` of shape `[..., T, head_dim]` by tables of shape `[T, head_dim // 2]`."""
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2)
