"""Normalisation layers."""

import torch
from torch import Tensor, nn

from scratchgpt.config import NormKind


class RMSNorm(nn.Module):
    """Root-mean-square normalisation (Zhang and Sennrich, 2019).

    Unlike LayerNorm it does not subtract the mean and has no bias, which is one
    fewer reduction per call and one fewer parameter vector per layer.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * scale).type_as(x) * self.weight


def make_norm(kind: NormKind, dim: int) -> nn.Module:
    if kind == "rmsnorm":
        return RMSNorm(dim)
    return nn.LayerNorm(dim)
