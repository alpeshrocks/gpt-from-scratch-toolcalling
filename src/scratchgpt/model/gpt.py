"""The decoder-only transformer.

Structure and initialisation follow the GPT-2 lineage as popularised by nanoGPT
(pre-norm residual blocks, weight tying, scaled initialisation of residual
projections). Rotary embeddings, RMSNorm, the explicit attention and the cache
are written for this repository; see the attribution section of the README.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from scratchgpt.config import ModelConfig
from scratchgpt.kv_hooks import KVCompressHook
from scratchgpt.model.attention import CausalSelfAttention, KVCache, LayerCache
from scratchgpt.model.norm import make_norm

IGNORE_INDEX = -100


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.mlp_ratio * config.d_model
        self.fc = nn.Linear(config.d_model, hidden, bias=False)
        self.proj = nn.Linear(hidden, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.dropout(self.proj(F.gelu(self.fc(x))))
        return out


class Block(nn.Module):
    """Pre-norm residual block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = make_norm(config.norm, config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = make_norm(config.norm, config.d_model)
        self.mlp = MLP(config)

    def forward(
        self,
        x: Tensor,
        cache: LayerCache | None,
        offset: int,
        kv_hook: KVCompressHook | None = None,
    ) -> tuple[Tensor, LayerCache]:
        attended, new_cache = self.attn(self.norm1(x), cache, offset, kv_hook=kv_hook)
        x = x + attended
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class GPT(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = (
            nn.Embedding(config.block_size, config.d_model) if config.pos == "learned" else None
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm_f = make_norm(config.norm, config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for block in self.blocks:
            assert isinstance(block, Block)
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.proj.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        """Unique parameters; the tied output matrix is counted once."""
        return sum(p.numel() for p in self.parameters())

    def new_cache(self) -> KVCache:
        return KVCache.empty(self.config.n_layer)

    def forward(
        self,
        idx: Tensor,
        cache: KVCache | None = None,
        kv_hook: KVCompressHook | None = None,
    ) -> Tensor:
        """Return logits `[B, T, vocab]` for token ids `[B, T]`.

        When `cache` is given, `idx` holds only tokens that the cache has not seen;
        the cache is extended in place. When `kv_hook` is also provided, each layer
        compresses its stored keys and values while `cache.length` continues to
        track the logical sequence offset for positional encoding.
        """
        _, steps = idx.shape
        offset = 0 if cache is None else cache.length
        if offset + steps > self.config.block_size:
            raise ValueError(
                f"sequence of length {offset + steps} exceeds block_size {self.config.block_size}"
            )
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            positions = torch.arange(offset, offset + steps, device=idx.device)
            x = x + self.pos_emb(positions)
        x = self.drop(x)
        active_hook = kv_hook if cache is not None else None
        for index, block in enumerate(self.blocks):
            layer_cache = None if cache is None else cache.layers[index]
            x, new_layer_cache = block(x, layer_cache, offset, kv_hook=active_hook)
            if cache is not None:
                cache.layers[index] = new_layer_cache
        if cache is not None:
            cache.length = offset + steps
        logits: Tensor = self.lm_head(self.norm_f(x))
        return logits

    def loss(self, idx: Tensor, targets: Tensor) -> Tensor:
        """Mean next-token cross-entropy; targets equal to `IGNORE_INDEX` are skipped."""
        logits = self(idx)
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(), targets.view(-1), ignore_index=IGNORE_INDEX
        )
