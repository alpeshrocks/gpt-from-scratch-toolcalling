"""Low-rank adaptation (Hu et al., 2021), implemented by hand.

A frozen linear layer `W` gains a trainable update `(alpha / r) * B @ A` with
`A` of shape `[r, in]` and `B` of shape `[out, r]`. `B` starts at zero, so the
adapted model is initially identical to the base model. `merge` folds the update
into `W` so that inference costs nothing extra; `unmerge` subtracts it again.
"""

import math
import re
from collections.abc import Iterator, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# The scratch model's attention and MLP matrices. The output head is excluded on
# purpose: it shares its weight with the token embedding, so merging an update
# into it would silently change the embedding as well.
GPT_TARGETS: tuple[str, ...] = (r"blocks\.\d+\.attn\.(qkv|proj)", r"blocks\.\d+\.mlp\.(fc|proj)")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be at least 1")
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        self.merged = False
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        weight = base.weight
        self.lora_a = nn.Parameter(
            torch.empty(rank, base.in_features, dtype=weight.dtype, device=weight.device)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, rank, dtype=weight.dtype, device=weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def delta(self) -> Tensor:
        """The dense weight update this adapter represents."""
        return (self.lora_b @ self.lora_a) * self.scaling

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.base(x)
        if self.merged:
            return out
        update = F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b)
        return out + update * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        if not self.merged:
            self.base.weight.add_(self.delta())
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight.sub_(self.delta())
            self.merged = False


def _lora_modules(model: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module


def apply_lora(
    model: nn.Module,
    rank: int,
    alpha: float,
    targets: Sequence[str] = GPT_TARGETS,
    dropout: float = 0.0,
) -> list[str]:
    """Wrap every `nn.Linear` whose qualified name fully matches one of `targets`.

    All other parameters are frozen. Returns the names of the wrapped modules.
    """
    patterns = [re.compile(target) for target in targets]
    wrapped: list[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(pattern.fullmatch(name) for pattern in patterns):
            continue
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, LoRALinear(module, rank, alpha, dropout))
        wrapped.append(name)
    if not wrapped:
        raise ValueError("no linear layer matched the LoRA target patterns")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("lora_a" in name or "lora_b" in name)
    return wrapped


def lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Only the adapter tensors: the artefact a LoRA fine-tune needs to ship."""
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if "lora_a" in name or "lora_b" in name
    }


def load_lora_state_dict(model: nn.Module, state: dict[str, Tensor]) -> None:
    own = dict(model.named_parameters())
    missing = [name for name in state if name not in own]
    expected = [name for name in own if ("lora_a" in name or "lora_b" in name)]
    absent = [name for name in expected if name not in state]
    if missing or absent:
        raise ValueError(f"adapter mismatch: unexpected {missing}, missing {absent}")
    with torch.no_grad():
        for name, tensor in state.items():
            own[name].copy_(tensor)


def count_lora_parameters(model: nn.Module) -> int:
    return sum(module.lora_a.numel() + module.lora_b.numel() for _, module in _lora_modules(model))


def merge_lora(model: nn.Module) -> None:
    for _, module in _lora_modules(model):
        module.merge()


def unmerge_lora(model: nn.Module) -> None:
    for _, module in _lora_modules(model):
        module.unmerge()


def strip_lora(model: nn.Module) -> None:
    """Merge every adapter and put the plain linear layers back in place.

    Afterwards the model has its original module tree (and state-dict keys), with
    the fine-tuned weights, and every parameter is trainable again.
    """
    for name, module in list(_lora_modules(model)):
        module.merge()
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, module.base)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
