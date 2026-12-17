"""Shared fixtures: a small tokenizer and a small model, built once per session."""

import pytest
import torch

from scratchgpt.config import ModelConfig
from scratchgpt.data import bundled_stories
from scratchgpt.model import GPT
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall import encode_example, generate_examples, serialize_call


@pytest.fixture(autouse=True)
def _limit_threads() -> None:
    torch.set_num_threads(2)


def _training_texts() -> list[str]:
    examples = generate_examples(300, seed=7)
    calls = [f"{e.request} {serialize_call(e.call)} {e.answer or ''}" for e in examples]
    return [*bundled_stories(), *calls]


@pytest.fixture(scope="session")
def tokenizer() -> BPETokenizer:
    return BPETokenizer.train(_training_texts(), vocab_size=700)


@pytest.fixture(scope="session")
def tiny_config(tokenizer: BPETokenizer) -> ModelConfig:
    return ModelConfig(vocab_size=len(tokenizer), block_size=192, n_layer=2, n_head=2, d_model=32)


@pytest.fixture
def tiny_model(tiny_config: ModelConfig) -> GPT:
    torch.manual_seed(0)
    return GPT(tiny_config).eval()


@pytest.fixture(scope="session")
def encoded_examples(tokenizer: BPETokenizer) -> list[tuple[list[int], list[int]]]:
    return [encode_example(tokenizer, e) for e in generate_examples(200, seed=11)]
