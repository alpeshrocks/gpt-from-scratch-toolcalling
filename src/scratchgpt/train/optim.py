"""Optimiser parameter groups and the learning-rate schedule."""

import math

from torch import nn

from scratchgpt.config import TrainConfig


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, object]]:
    """Split trainable parameters into a decayed and an undecayed group.

    Matrices (linear and embedding weights, LoRA factors) are decayed. Vectors
    (normalisation gains, biases) are not: shrinking a gain towards zero fights
    the normalisation instead of regularising it. A tied matrix appears once,
    because `named_parameters` already de-duplicates shared tensors.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for _, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (decay if parameter.dim() >= 2 else no_decay).append(parameter)
    groups: list[dict[str, object]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def lr_at(step: int, config: TrainConfig) -> float:
    """Linear warm-up to the peak rate, then cosine decay to `min_lr_ratio * peak`.

    `step` is the zero-based index of the update about to be applied.
    """
    peak = config.learning_rate
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return peak * (step + 1) / config.warmup_steps
    if step >= config.max_steps:
        return peak * config.min_lr_ratio
    span = max(1, config.max_steps - config.warmup_steps)
    progress = (step - config.warmup_steps) / span
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    floor = peak * config.min_lr_ratio
    return floor + (peak - floor) * cosine
