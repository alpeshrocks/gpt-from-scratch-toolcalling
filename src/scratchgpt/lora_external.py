"""Apply this repository's LoRA to an open-weight causal language model.

The model is loaded through `transformers` (optional extra `hf`); everything
after loading is this repository's own code: the adapters, the label masking and
the training loop. The fine-tune itself is not run in this build (it needs a GPU
and a multi-gigabyte download); the code path is unit-tested on small randomly
initialised stand-ins, including a tiny random `transformers` model.
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from scratchgpt.config import TrainConfig
from scratchgpt.constrain.schema import dumps
from scratchgpt.data.batching import ExampleDataset
from scratchgpt.lora import apply_lora, count_lora_parameters, lora_state_dict
from scratchgpt.model.gpt import IGNORE_INDEX
from scratchgpt.toolcall.engine import CallOutput
from scratchgpt.toolcall.format import Example, parse_call, serialize_call
from scratchgpt.toolcall.metrics import ToolMetrics, aggregate_scores, score_output
from scratchgpt.train.metrics import MetricSink
from scratchgpt.train.trainer import Trainer, TrainSummary

logger = logging.getLogger(__name__)

# Attention projections of Llama-, Qwen- and Mistral-style models in `transformers`.
HF_ATTENTION_TARGETS: tuple[str, ...] = (r".*\.(q_proj|k_proj|v_proj|o_proj)",)
DEFAULT_EXTERNAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

Encode = Callable[[str], list[int]]
Decode = Callable[[list[int]], str]


class CausalLMWrapper(nn.Module):
    """Give any module that maps token ids to logits the trainer's `loss` interface.

    `transformers` models return an object with a `.logits` attribute; plain
    modules return the tensor itself. Both are accepted.
    """

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, idx: Tensor) -> Tensor:
        output = self.inner(idx)
        logits = getattr(output, "logits", output)
        if not isinstance(logits, Tensor):
            raise TypeError("the wrapped model did not return logits")
        return logits

    def loss(self, idx: Tensor, targets: Tensor) -> Tensor:
        logits = self(idx)
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(), targets.view(-1), ignore_index=IGNORE_INDEX
        )


def render_example(example: Example) -> tuple[str, str]:
    """Plain-text prompt and target for a model with its own tokenizer.

    The target is the same strict JSON call that the scratch model learns, so
    both models are scored by the same parser.
    """
    tools = dumps([tool.model_dump() for tool in example.tools])
    prompt = f"Tools: {tools}\nUser: {example.request}\nCall: "
    tool = next((t for t in example.tools if t.name == example.call.name), None)
    return prompt, serialize_call(example.call, tool)


def encode_examples(
    examples: Sequence[Example], encode: Encode, end_id: int, max_tokens: int
) -> list[tuple[list[int], list[int]]]:
    """Token ids and label masks; examples longer than `max_tokens` are dropped."""
    encoded: list[tuple[list[int], list[int]]] = []
    for example in examples:
        prompt_text, target_text = render_example(example)
        prompt, target = encode(prompt_text), [*encode(target_text), end_id]
        if len(prompt) + len(target) > max_tokens:
            continue
        encoded.append(([*prompt, *target], [IGNORE_INDEX] * len(prompt) + target))
    return encoded


@dataclass(frozen=True)
class ExternalFinetune:
    wrapped_modules: list[str]
    trainable_parameters: int
    total_parameters: int
    summary: TrainSummary
    adapter: dict[str, Tensor]


def finetune_with_lora(
    model: nn.Module,
    examples: Sequence[tuple[Sequence[int], Sequence[int]]],
    pad_id: int,
    config: TrainConfig,
    rank: int = 8,
    alpha: float = 16.0,
    targets: Sequence[str] = HF_ATTENTION_TARGETS,
    max_tokens: int = 1024,
    sinks: Sequence[MetricSink] = (),
) -> ExternalFinetune:
    """Freeze `model`, add adapters to the matching linear layers and train them."""
    wrapped = apply_lora(model, rank, alpha, targets)
    learner = CausalLMWrapper(model)
    data = ExampleDataset(examples, block_size=max_tokens, pad_id=pad_id)
    trainer = Trainer(learner, data, data, config, sinks=sinks)
    summary = trainer.fit()
    return ExternalFinetune(
        wrapped_modules=wrapped,
        trainable_parameters=count_lora_parameters(model),
        total_parameters=sum(p.numel() for p in model.parameters()),
        summary=summary,
        adapter=lora_state_dict(model),
    )


@torch.no_grad()
def greedy_complete(
    model: CausalLMWrapper, prompt: Sequence[int], end_id: int, max_new_tokens: int
) -> list[int]:
    """Greedy decoding for any wrapped model, without a cache.

    The whole sequence is re-run for every new token. That is quadratic, and
    acceptable here because a tool call is a few dozen tokens and this path only
    scores a model before and after fine-tuning.
    """
    device = next(model.parameters()).device
    ids = list(prompt)
    for _ in range(max_new_tokens):
        logits = model(torch.tensor([ids], device=device))[0, -1]
        token = int(torch.argmax(logits).item())
        if token == end_id:
            break
        ids.append(token)
    return ids[len(prompt) :]


def evaluate_external(
    model: nn.Module,
    examples: Sequence[Example],
    encode: Encode,
    decode: Decode,
    end_id: int,
    max_new_tokens: int = 128,
) -> ToolMetrics:
    """Score unconstrained tool calls with the same parser and rates as the scratch model."""
    wrapper = model if isinstance(model, CausalLMWrapper) else CausalLMWrapper(model)
    was_training = wrapper.training
    wrapper.eval()
    started = time.perf_counter()
    scores, tokens = [], 0
    for example in examples:
        prompt = encode(render_example(example)[0])
        produced = greedy_complete(wrapper, prompt, end_id, max_new_tokens)
        text = decode(produced)
        output = CallOutput(
            text, parse_call(text, example.tools), len(prompt), len(produced), constrained=False
        )
        scores.append(score_output(output, example))
        tokens += len(produced)
    wrapper.train(was_training)
    return aggregate_scores(scores, tokens, time.perf_counter() - started)


def load_hf_causal_lm(
    model_id: str, revision: str | None = None, dtype: torch.dtype = torch.float32
) -> tuple[nn.Module, Encode, Decode, int, int]:
    """Load a `transformers` causal LM; return (model, encode, decode, end id, pad id)."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "the open-weight fine-tune needs the optional dependency: uv sync --extra hf"
        ) from error
    tokenizer: Any = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model: nn.Module = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype
    )
    end_id = tokenizer.eos_token_id
    if end_id is None:
        raise ValueError(f"{model_id} has no end-of-sequence token")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end_id

    def encode(text: str) -> list[int]:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]

    def decode(ids: list[int]) -> str:
        return str(tokenizer.decode(ids, skip_special_tokens=True))

    return model, encode, decode, int(end_id), int(pad_id)


def save_adapter(result: ExternalFinetune, path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"adapter": result.adapter, "metadata": metadata}, path)
