"""Multi-head causal self-attention with an optional key-value cache."""

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from scratchgpt.config import ModelConfig
from scratchgpt.kv_hooks import KVCompressHook
from scratchgpt.model.rope import apply_rope, rope_tables


@dataclass
class LayerCache:
    """Keys and values of one layer for the tokens seen so far: `[B, H, T, head_dim]`."""

    keys: Tensor
    values: Tensor


@dataclass
class KVCache:
    """Per-layer caches plus the number of positions already processed.

    The model appends to it in place. Keys are stored after the rotary rotation,
    so a cached key never needs to know its position again.
    """

    layers: list[LayerCache | None] = field(default_factory=list)
    length: int = 0

    @classmethod
    def empty(cls, n_layer: int) -> "KVCache":
        return cls(layers=[None] * n_layer, length=0)


class CausalSelfAttention(nn.Module):
    """Attention written out explicitly: scores, causal mask, softmax, weighted sum."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.use_rope = config.pos == "rotary"
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)
        self.causal_mask: Tensor
        if self.use_rope:
            cos, sin = rope_tables(self.head_dim, config.block_size, config.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.rope_cos: Tensor
        self.rope_sin: Tensor

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, steps, _ = x.shape
        return x.view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        cache: LayerCache | None,
        offset: int,
        kv_hook: KVCompressHook | None = None,
    ) -> tuple[Tensor, LayerCache]:
        """Attend over `x` (`[B, T, C]`), whose first token sits at position `offset`.

        With a cache, `x` holds only the new tokens; their queries attend to the
        cached keys and to the new keys under the causal mask. When `kv_hook` is
        provided, the concatenated keys and values are compressed before being
        returned in the new `LayerCache`.
        """
        batch, steps, channels = x.shape
        q, k, v = (self._split_heads(part) for part in self.qkv(x).chunk(3, dim=-1))
        if self.use_rope:
            cos = self.rope_cos[offset : offset + steps]
            sin = self.rope_sin[offset : offset + steps]
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        cached = 0
        if cache is not None:
            cached = cache.keys.shape[2]
            k = torch.cat((cache.keys, k), dim=2)
            v = torch.cat((cache.values, v), dim=2)
        total = k.shape[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Row i of the mask belongs to the i-th new token, which sits after
        # `cached` earlier keys and may see every key up to and including its own.
        mask = self.causal_mask[cached : cached + steps, :total]
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = self.attn_dropout(F.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).reshape(batch, steps, channels)
        if kv_hook is not None:
            k, v = kv_hook.compress(k, v, weights)
        return self.resid_dropout(self.proj(out)), LayerCache(keys=k, values=v)
