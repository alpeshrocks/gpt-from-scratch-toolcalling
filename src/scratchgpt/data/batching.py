"""Batch sources for the training loop.

Every source draws its randomness from a generator that the trainer owns and
checkpoints, which is what makes resumption exact.
"""

from collections.abc import Sequence
from typing import Protocol

import torch
from torch import Tensor

from scratchgpt.model.gpt import IGNORE_INDEX

_EVAL_SEED_OFFSET = 1_000_003


class BatchSource(Protocol):
    def sample(self, generator: torch.Generator, batch_size: int) -> tuple[Tensor, Tensor]:
        """Return inputs and targets of shape `[batch_size, T]` on the CPU."""
        ...


def fixed_batches(
    source: BatchSource, count: int, batch_size: int, seed: int
) -> list[tuple[Tensor, Tensor]]:
    """The same `count` batches on every call, so that evaluations are comparable.

    A private generator is used, so evaluating never advances the training
    sampler; resumption stays exact whatever the evaluation cadence.
    """
    generator = torch.Generator().manual_seed(seed + _EVAL_SEED_OFFSET)
    return [source.sample(generator, batch_size) for _ in range(count)]


class StreamDataset:
    """Random windows over one long token stream (language-model pre-training)."""

    def __init__(self, tokens: Sequence[int] | Tensor, block_size: int) -> None:
        # int32 storage halves the memory of a large corpus; batches are cast to int64.
        self.tokens = torch.as_tensor(tokens, dtype=torch.int32)
        self.block_size = block_size
        if self.tokens.numel() < block_size + 2:
            raise ValueError("the token stream is shorter than one training window")

    def __len__(self) -> int:
        return int(self.tokens.numel())

    def sample(self, generator: torch.Generator, batch_size: int) -> tuple[Tensor, Tensor]:
        high = self.tokens.numel() - self.block_size - 1
        starts = torch.randint(0, high + 1, (batch_size,), generator=generator)
        offsets = torch.arange(self.block_size)
        index = starts[:, None] + offsets[None, :]
        return self.tokens[index].long(), self.tokens[index + 1].long()


class ExampleDataset:
    """Whole examples with a per-token label mask (supervised fine-tuning).

    Each example is `(ids, labels)` of equal length, where `labels[i]` is either
    `ids[i]` (this token is a training target) or `IGNORE_INDEX` (prompt text).
    """

    def __init__(
        self, examples: Sequence[tuple[Sequence[int], Sequence[int]]], block_size: int, pad_id: int
    ) -> None:
        if not examples:
            raise ValueError("an example dataset needs at least one example")
        self.examples: list[tuple[Tensor, Tensor]] = []
        for ids, labels in examples:
            if len(ids) != len(labels):
                raise ValueError("ids and labels must have the same length")
            if len(ids) > block_size + 1:
                raise ValueError(
                    f"an example of {len(ids)} tokens does not fit block_size {block_size}"
                )
            if len(ids) < 2:
                raise ValueError("an example needs at least two tokens")
            self.examples.append(
                (torch.as_tensor(ids, dtype=torch.long), torch.as_tensor(labels, dtype=torch.long))
            )
        self.pad_id = pad_id

    def __len__(self) -> int:
        return len(self.examples)

    def sample(self, generator: torch.Generator, batch_size: int) -> tuple[Tensor, Tensor]:
        picks = torch.randint(0, len(self.examples), (batch_size,), generator=generator).tolist()
        chosen = [self.examples[i] for i in picks]
        width = max(ids.numel() for ids, _ in chosen) - 1
        inputs = torch.full((batch_size, width), self.pad_id, dtype=torch.long)
        targets = torch.full((batch_size, width), IGNORE_INDEX, dtype=torch.long)
        for row, (ids, labels) in enumerate(chosen):
            length = ids.numel() - 1
            inputs[row, :length] = ids[:-1]
            targets[row, :length] = labels[1:]
        return inputs, targets
