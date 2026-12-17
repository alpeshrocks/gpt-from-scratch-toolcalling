"""The open-weight LoRA path, exercised on small randomly initialised stand-ins."""

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from scratchgpt.config import TrainConfig
from scratchgpt.lora import LoRALinear, merge_lora
from scratchgpt.lora_external import (
    DEFAULT_EXTERNAL_MODEL,
    HF_ATTENTION_TARGETS,
    CausalLMWrapper,
    encode_examples,
    evaluate_external,
    finetune_with_lora,
    greedy_complete,
    render_example,
    save_adapter,
)
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall import generate_examples
from scratchgpt.toolcall.glaive import parse_row

CONFIG = TrainConfig(max_steps=25, batch_size=4, warmup_steps=2, learning_rate=2e-2,
                     eval_interval=0, eval_batches=1, num_threads=1)  # fmt: skip


class StandInLayer(nn.Module):
    """A decoder layer that uses the module names of Llama-style `transformers` models."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.up_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        steps = x.shape[1]
        scores = self.q_proj(x) @ self.k_proj(x).transpose(1, 2) / x.shape[-1] ** 0.5
        mask = torch.tril(torch.ones(steps, steps, dtype=torch.bool))
        weights = scores.masked_fill(~mask, float("-inf")).softmax(-1)
        x = x + self.o_proj(weights @ self.v_proj(x))
        return x + torch.tanh(self.up_proj(x))


class StandInOutput:
    def __init__(self, logits: Tensor) -> None:
        self.logits = logits


class StandInLM(nn.Module):
    """Random tiny causal LM whose forward returns an object with `.logits`."""

    def __init__(self, vocab_size: int, dim: int = 24) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList(StandInLayer(dim) for _ in range(2))
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids: Tensor) -> StandInOutput:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return StandInOutput(self.lm_head(x))


def _encoded(tokenizer: BPETokenizer, count: int = 24) -> list[tuple[list[int], list[int]]]:
    examples = generate_examples(count, seed=2)
    return encode_examples(examples, tokenizer.encode, tokenizer.special_id("<|end|>"), 1024)


def test_render_and_encode(tokenizer: BPETokenizer) -> None:
    example = generate_examples(1, seed=2)[0]
    prompt, target = render_example(example)
    assert prompt.startswith('Tools: [{"name":') and prompt.endswith("Call: ")
    assert example.request in prompt
    assert target.startswith('{"name":"' + example.call.name)
    (ids, labels), = encode_examples([example], tokenizer.encode,
                                     tokenizer.special_id("<|end|>"), 1024)  # fmt: skip
    supervised = [i for i, label in zip(ids, labels, strict=True) if label != -100]
    assert tokenizer.decode(supervised) == target + "<|end|>"
    assert encode_examples([example], tokenizer.encode, 0, max_tokens=10) == []


def test_public_dataset_rows_feed_the_same_pipeline(tokenizer: BPETokenizer) -> None:
    from test_toolcall_glaive import CHAT_CALLS, SYSTEM_TWO

    examples = parse_row(SYSTEM_TWO, CHAT_CALLS).examples
    encoded = encode_examples(examples, tokenizer.encode, tokenizer.special_id("<|end|>"), 2048)
    assert len(encoded) == 2
    assert '"include_symbols":true' in tokenizer.decode(encoded[1][0])


def test_lora_finetune_on_a_stand_in_model(tokenizer: BPETokenizer, tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = StandInLM(len(tokenizer))
    before = {name: p.clone() for name, p in model.named_parameters()}
    encoded = _encoded(tokenizer)
    first_loss = (
        CausalLMWrapper(model)
        .loss(torch.tensor([encoded[0][0][:-1]]), torch.tensor([encoded[0][1][1:]]))
        .item()
    )
    result = finetune_with_lora(model, encoded, tokenizer.special_id("<|pad|>"), CONFIG,
                                rank=4, alpha=8.0)  # fmt: skip
    assert len(result.wrapped_modules) == 8
    assert all(name.rsplit(".", 1)[-1] in ("q_proj", "k_proj", "v_proj", "o_proj")
               for name in result.wrapped_modules)  # fmt: skip
    assert isinstance(model.layers[0].up_proj, nn.Linear)  # type: ignore[union-attr]
    assert isinstance(model.layers[0].q_proj, LoRALinear)  # type: ignore[union-attr]
    assert result.trainable_parameters == 8 * 4 * (24 + 24)
    assert result.trainable_parameters < result.total_parameters
    assert result.summary.train_loss < first_loss
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            original = before[name.replace(".base.weight", ".weight")]
            assert torch.equal(parameter, original), name
    assert set(result.adapter) == {n for n, _ in model.named_parameters() if "lora_" in n}

    idx = torch.tensor([encoded[0][0]])
    wrapper = CausalLMWrapper(model).eval()
    adapted = wrapper(idx)
    merge_lora(model)
    assert torch.allclose(wrapper(idx), adapted, atol=1e-5)

    save_adapter(result, tmp_path / "adapter.pt", {"model": "stand-in", "rank": 4})
    payload = torch.load(tmp_path / "adapter.pt", weights_only=True)
    assert payload["metadata"] == {"model": "stand-in", "rank": 4}
    assert payload["adapter"].keys() == result.adapter.keys()


def test_wrapper_accepts_plain_tensors_and_rejects_other_outputs() -> None:
    plain = CausalLMWrapper(nn.Sequential(nn.Embedding(10, 4), nn.Linear(4, 10)))
    assert plain(torch.tensor([[1, 2, 3]])).shape == (1, 3, 10)
    with pytest.raises(TypeError, match="logits"):
        CausalLMWrapper(_NoLogits())(torch.tensor([[1]]))


class _NoLogits(nn.Module):
    def forward(self, idx: Tensor) -> str:
        return "nothing"


def test_lora_on_a_random_transformers_model(tokenizer: BPETokenizer) -> None:
    """Same path on a real `transformers` architecture, randomly initialised (no download)."""
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512,
    )  # fmt: skip
    model = transformers.LlamaForCausalLM(config)
    result = finetune_with_lora(model, _encoded(tokenizer, 8), tokenizer.special_id("<|pad|>"),
                                TrainConfig(max_steps=4, batch_size=2, warmup_steps=1,
                                            eval_interval=0, eval_batches=1, num_threads=1),
                                rank=2, alpha=4.0)  # fmt: skip
    assert len(result.wrapped_modules) == 2 * 4
    assert all(".self_attn." in name for name in result.wrapped_modules)
    assert torch.isfinite(torch.tensor(result.summary.train_loss))
    assert result.trainable_parameters == 8 * 2 * (32 + 32)


def test_defaults_name_a_one_to_three_billion_parameter_model() -> None:
    assert DEFAULT_EXTERNAL_MODEL == "Qwen/Qwen2.5-1.5B-Instruct"
    assert HF_ATTENTION_TARGETS == (r".*\.(q_proj|k_proj|v_proj|o_proj)",)


class _Scripted(nn.Module):
    """Emits a fixed token sequence after any prompt, then the end token."""

    def __init__(self, script: list[int], vocab_size: int, prompt_length: int) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))
        self.script, self.vocab_size, self.prompt_length = script, vocab_size, prompt_length

    def forward(self, idx: Tensor) -> Tensor:
        logits = torch.zeros(idx.shape[0], idx.shape[1], self.vocab_size)
        logits[:, -1, self.script[idx.shape[1] - self.prompt_length]] = 10.0
        return logits


def test_external_evaluation_scores_generated_calls(tokenizer: BPETokenizer) -> None:
    example = generate_examples(1, seed=2)[0]
    prompt_text, target_text = render_example(example)
    end = tokenizer.special_id("<|end|>")
    prompt = tokenizer.encode(prompt_text)

    perfect = _Scripted([*tokenizer.encode(target_text), end], len(tokenizer), len(prompt))
    assert tokenizer.decode(greedy_complete(CausalLMWrapper(perfect), prompt, end, 200)) == (
        target_text
    )
    metrics = evaluate_external(perfect, [example], tokenizer.encode, tokenizer.decode, end)
    assert metrics.examples == 1 and metrics.correct_argument_rate == 1.0

    babble = _Scripted([*tokenizer.encode("I cannot help with that."), end], len(tokenizer),
                       len(prompt))  # fmt: skip
    wrong = evaluate_external(babble, [example], tokenizer.encode, tokenizer.decode, end)
    assert wrong.parse_rate == 0.0 and wrong.correct_tool_rate == 0.0

    endless = _Scripted(tokenizer.encode("a") * 50, len(tokenizer), len(prompt))
    assert len(greedy_complete(CausalLMWrapper(endless), prompt, end, 7)) == 7
