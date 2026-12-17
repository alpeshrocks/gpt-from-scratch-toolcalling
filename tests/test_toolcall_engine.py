import pytest
import torch

from scratchgpt.config import ModelConfig, TrainConfig
from scratchgpt.data import ExampleDataset
from scratchgpt.generate import SamplingConfig
from scratchgpt.model import GPT
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall import (
    TOOL_UNIVERSE,
    ToolCall,
    ToolCaller,
    ToolSpec,
    evaluate_tool_calling,
    generate_examples,
    generate_split,
    score_output,
)
from scratchgpt.toolcall.synth import tool_by_name
from scratchgpt.train import Trainer


def test_untrained_model_constrained_is_always_valid(
    tiny_model: GPT, tokenizer: BPETokenizer
) -> None:
    caller = ToolCaller(tiny_model, tokenizer)
    examples = generate_examples(12, seed=1)
    constrained, _ = evaluate_tool_calling(caller, examples, constrained=True)
    unconstrained, failures = evaluate_tool_calling(caller, examples, constrained=False)
    assert constrained.valid_json_rate == 1.0 and constrained.parse_rate == 1.0
    assert unconstrained.valid_json_rate == 0.0
    assert constrained.examples == 12 and constrained.mean_completion_tokens > 0
    assert failures and {"request", "gold", "output", "error", "offered"} <= failures[0].keys()
    with pytest.raises(ValueError, match="no examples"):
        evaluate_tool_calling(caller, [], constrained=True)


def test_scores_are_nested(tiny_model: GPT, tokenizer: BPETokenizer) -> None:
    caller = ToolCaller(tiny_model, tokenizer)
    example = generate_examples(1, seed=1)[0]
    output = caller.call(example.tools, example.request, constrained=True)
    score = score_output(output, example)
    assert score.parses and score.valid
    assert not score.correct_arguments or score.correct_tool
    sampled = caller.call(example.tools, example.request, True, SamplingConfig(temperature=1.0), 3)
    again = caller.call(example.tools, example.request, True, SamplingConfig(temperature=1.0), 3)
    assert sampled.text == again.text and sampled.parsed.schema_valid


def test_tool_that_cannot_fit_the_budget_is_reported(
    tiny_model: GPT, tokenizer: BPETokenizer
) -> None:
    caller = ToolCaller(tiny_model, tokenizer, max_call_tokens=40)
    with pytest.raises(ValueError, match="shortest valid call"):
        caller.call([tool_by_name("search_flights")], "fly", constrained=True)
    with pytest.raises(ValueError, match="room for a prompt"):
        ToolCaller(tiny_model, tokenizer, max_call_tokens=10_000)
    other = GPT(ModelConfig(vocab_size=300, block_size=32, n_layer=1, n_head=2, d_model=16))
    with pytest.raises(ValueError, match="vocabulary size"):
        ToolCaller(other, tokenizer)


def test_answer_and_complete_return_text(tiny_model: GPT, tokenizer: BPETokenizer) -> None:
    caller = ToolCaller(tiny_model, tokenizer)
    tools = [tool_by_name("set_timer")]
    call = ToolCall(name="set_timer", arguments={"minutes": 5})
    reply = caller.answer(tools, "Set a timer for 5 minutes.", call, '{"status":"ok"}', 8)
    assert reply.completion_tokens <= 8 and reply.prompt_tokens > 10
    assert "<|" not in reply.text
    plain = caller.complete("The little robot", max_new_tokens=6)
    assert plain.completion_tokens <= 6
    assert caller.complete("", max_new_tokens=3).prompt_tokens == 1


@pytest.mark.slow
def test_fine_tuning_teaches_the_format(tokenizer: BPETokenizer) -> None:
    """End to end at toy scale: train on synthetic calls, then score held-out requests.

    Unconstrained validity must rise from zero, and constrained decoding must be
    valid on every example with at least the unconstrained accuracy.
    """
    from scratchgpt.toolcall import encode_example

    torch.manual_seed(0)
    config = ModelConfig(vocab_size=len(tokenizer), block_size=192, n_layer=2, n_head=4,
                         d_model=96)  # fmt: skip
    model = GPT(config)
    train, test = generate_split(3000, 40, seed=0)
    data = ExampleDataset([encode_example(tokenizer, e) for e in train], config.block_size,
                          tokenizer.special_id("<|pad|>"))  # fmt: skip
    trainer = Trainer(model, data, None, TrainConfig(max_steps=700, batch_size=32, warmup_steps=30,
                                                     learning_rate=3e-3, eval_interval=0,
                                                     num_threads=2))  # fmt: skip
    summary = trainer.fit()
    assert summary.train_loss < 0.5
    caller = ToolCaller(model.eval(), tokenizer)
    free, _ = evaluate_tool_calling(caller, test, constrained=False)
    constrained, _ = evaluate_tool_calling(caller, test, constrained=True)
    assert constrained.valid_json_rate == 1.0
    assert free.valid_json_rate > 0.5
    assert constrained.correct_tool_rate >= 0.8
    assert constrained.correct_argument_rate >= free.correct_argument_rate - 0.05


def test_universe_tools_fit_the_default_budget(tiny_model: GPT, tokenizer: BPETokenizer) -> None:
    caller = ToolCaller(tiny_model, tokenizer)
    output = caller.call(list(TOOL_UNIVERSE), "anything", constrained=True)
    assert output.parsed.schema_valid
    empty = ToolSpec(name="ping")
    assert caller.call([empty], "ping", True).text == '{"name":"ping","arguments":{}}'
