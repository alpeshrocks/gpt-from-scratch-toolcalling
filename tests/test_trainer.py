import json
from pathlib import Path

import pytest
import torch

from scratchgpt.config import ModelConfig, TrainConfig
from scratchgpt.data import ExampleDataset, StreamDataset, bundled_stories, encode_stories
from scratchgpt.model import GPT
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.train import (
    Checkpoint,
    JsonlSink,
    TensorBoardSink,
    Trainer,
    load_model,
    plot_loss_curve,
    save_model,
    seed_everything,
)
from scratchgpt.train.metrics import read_metrics


def _stream(tokenizer: BPETokenizer, block_size: int = 16) -> StreamDataset:
    return StreamDataset(encode_stories(tokenizer, bundled_stories()), block_size)


def _trainer(
    tokenizer: BPETokenizer, config: TrainConfig, dropout: float = 0.0, **kwargs: object
) -> Trainer:
    seed_everything(config.seed)
    model_config = ModelConfig(vocab_size=len(tokenizer), block_size=16, n_layer=2, n_head=2,
                               d_model=32, dropout=dropout)  # fmt: skip
    data = _stream(tokenizer)
    return Trainer(GPT(model_config), data, data, config, model_config=model_config.to_dict(),
                   **kwargs)  # type: ignore[arg-type]  # fmt: skip


def _weights(trainer: Trainer) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in trainer.model.state_dict().items()}


def _assert_identical(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> None:
    assert left.keys() == right.keys()
    for name in left:
        assert torch.equal(left[name], right[name]), name


CONFIG = TrainConfig(max_steps=12, batch_size=4, grad_accum=2, warmup_steps=3, eval_interval=5,
                     eval_batches=2, log_interval=1, learning_rate=1e-2, num_threads=1)  # fmt: skip


def test_same_seed_same_weights(tokenizer: BPETokenizer) -> None:
    first = _trainer(tokenizer, CONFIG)
    first.fit()
    second = _trainer(tokenizer, CONFIG)
    second.fit()
    _assert_identical(_weights(first), _weights(second))


def test_different_seed_different_weights(tokenizer: BPETokenizer) -> None:
    first = _trainer(tokenizer, CONFIG)
    first.fit()
    other = _trainer(tokenizer, TrainConfig(**{**CONFIG.to_dict(), "seed": 1}))
    other.fit()
    assert not torch.equal(first.model.tok_emb.weight, other.model.tok_emb.weight)  # type: ignore[union-attr, arg-type]


@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_exact_resumption(tokenizer: BPETokenizer, tmp_path: Path, dropout: float) -> None:
    """Train N steps == train k, checkpoint, rebuild everything, resume, train N - k."""
    straight = _trainer(tokenizer, CONFIG, dropout)
    straight.fit()

    path = tmp_path / "checkpoint.pt"
    first_half = _trainer(tokenizer, CONFIG, dropout)
    first_half.fit(until_step=5, checkpoint_path=path)
    assert first_half.step == 5

    # A different seed here proves that every bit of state comes from the file.
    seed_everything(999)
    resumed = _trainer(tokenizer, CONFIG, dropout)
    torch.manual_seed(12345)
    resumed.load_checkpoint(path)
    assert resumed.step == 5
    resumed.fit()

    assert resumed.step == straight.step == 12
    _assert_identical(_weights(straight), _weights(resumed))
    for a, b in zip(
        straight.optimizer.state_dict()["state"].values(),
        resumed.optimizer.state_dict()["state"].values(),
        strict=True,
    ):
        assert torch.equal(a["exp_avg_sq"], b["exp_avg_sq"])


def test_overfits_a_single_batch(tokenizer: BPETokenizer) -> None:
    torch.manual_seed(0)
    model_config = ModelConfig(vocab_size=len(tokenizer), block_size=16, n_layer=2, n_head=2,
                               d_model=64)  # fmt: skip
    tokens = encode_stories(tokenizer, bundled_stories())[:17]

    class OneBatch:
        def sample(self, generator: torch.Generator, batch_size: int) -> tuple[torch.Tensor, ...]:
            row = torch.tensor(tokens)
            return row[:-1].repeat(batch_size, 1), row[1:].repeat(batch_size, 1)

    config = TrainConfig(max_steps=150, batch_size=2, warmup_steps=10, learning_rate=3e-3,
                         weight_decay=0.0, eval_interval=0, num_threads=1)  # fmt: skip
    trainer = Trainer(GPT(model_config), OneBatch(), None, config)  # type: ignore[arg-type]
    first_loss = trainer.train_step()[0]
    summary = trainer.fit()
    assert first_loss > 5.0
    assert summary.train_loss < 0.05
    assert summary.val_loss is None


def test_gradient_accumulation_matches_one_large_batch(tokenizer: BPETokenizer) -> None:
    """Two micro-batches of 4 give the same gradient as one batch holding the same 8 rows.

    Gradients are compared rather than weights: the first Adam update is close to
    a sign function, which would amplify rounding noise in near-zero entries.
    """
    settings = {"max_steps": 1, "batch_size": 4, "warmup_steps": 0, "grad_clip": 0.0,
                "num_threads": 1}  # fmt: skip
    accumulated = _trainer(tokenizer, TrainConfig(grad_accum=2, **settings))  # type: ignore[arg-type]
    accumulated.train_step()

    single = _trainer(tokenizer, TrainConfig(grad_accum=1, **settings))  # type: ignore[arg-type]
    generator = torch.Generator().manual_seed(0)
    data = _stream(tokenizer)
    halves = [data.sample(generator, 4) for _ in range(2)]

    class Joined:
        def sample(self, generator: torch.Generator, batch_size: int) -> tuple[torch.Tensor, ...]:
            return torch.cat([h[0] for h in halves]), torch.cat([h[1] for h in halves])

    single.train_source = Joined()  # type: ignore[assignment]
    single.train_step()
    pairs = zip(accumulated.model.named_parameters(), single.model.parameters(), strict=True)
    for (name, left), right in pairs:
        assert left.grad is not None and right.grad is not None
        assert torch.allclose(left.grad, right.grad, atol=1e-6), name


def test_gradient_clipping_bounds_the_update(tokenizer: BPETokenizer) -> None:
    config = TrainConfig(max_steps=1, batch_size=4, warmup_steps=0, grad_clip=1e-3, num_threads=1)
    trainer = _trainer(tokenizer, config)
    _, _, norm_before_clip = trainer.train_step()
    assert norm_before_clip > 1e-3
    clipped = torch.sqrt(
        sum(p.grad.pow(2).sum() for p in trainer.model.parameters() if p.grad is not None)  # type: ignore[arg-type]
    )
    assert clipped.item() == pytest.approx(1e-3, rel=1e-3)


def test_metrics_log_and_loss_curve(tokenizer: BPETokenizer, tmp_path: Path) -> None:
    sink = JsonlSink(tmp_path / "metrics.jsonl")
    trainer = _trainer(tokenizer, CONFIG, sinks=[sink])
    summary = trainer.fit()
    sink.close()
    records = read_metrics(tmp_path / "metrics.jsonl")
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"]
    assert [r["step"] for r in train] == list(range(1, 13))
    assert [r["step"] for r in val] == [5, 10, 12]
    assert {"loss", "lr", "grad_norm", "elapsed_s", "tokens_per_s"} <= train[0].keys()
    assert summary.val_loss == pytest.approx(val[-1]["loss"])
    assert summary.tokens_seen == 12 * 2 * 4 * 16
    plot_loss_curve(tmp_path / "metrics.jsonl", tmp_path / "curve.png", "test run")
    assert (tmp_path / "curve.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_evaluation_is_repeatable_and_does_not_disturb_training(tokenizer: BPETokenizer) -> None:
    with_eval = _trainer(tokenizer, CONFIG)
    assert with_eval.evaluate() == with_eval.evaluate()
    with_eval.fit()
    no_eval = _trainer(tokenizer, TrainConfig(**{**CONFIG.to_dict(), "eval_interval": 0}))
    no_eval.val_source = None
    no_eval.fit()
    _assert_identical(_weights(with_eval), _weights(no_eval))


def test_mixed_precision_path_runs_on_cpu(tokenizer: BPETokenizer) -> None:
    config = TrainConfig(max_steps=3, batch_size=4, warmup_steps=0, amp=True, num_threads=1)
    trainer = _trainer(tokenizer, config)
    summary = trainer.fit()
    assert torch.isfinite(torch.tensor(summary.train_loss))
    assert not trainer.scaler.is_enabled()


def test_tensorboard_sink_writes_event_files(tmp_path: Path) -> None:
    pytest.importorskip("tensorboard")
    sink = TensorBoardSink(tmp_path / "tb")
    sink.log({"step": 1, "split": "train", "loss": 1.5, "note": "ignored"})
    sink.close()
    assert any(p.name.startswith("events.out.tfevents") for p in (tmp_path / "tb").iterdir())


def test_weights_only_checkpoint_round_trip(tokenizer: BPETokenizer, tmp_path: Path) -> None:
    trainer = _trainer(tokenizer, CONFIG)
    path = tmp_path / "model.pt"
    save_model(trainer.model, path, step=3)  # type: ignore[arg-type]
    loaded = load_model(path)
    assert not loaded.training
    _assert_identical(_weights(trainer), dict(loaded.state_dict()))
    assert Checkpoint.load(path).step == 3
    fresh = _trainer(tokenizer, CONFIG)
    with pytest.raises(ValueError, match="weights only"):
        fresh.load_checkpoint(path)


def test_checkpoint_rejects_unknown_version(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save({"format_version": 0}, path)
    with pytest.raises(ValueError, match="version"):
        Checkpoint.load(path)


def test_trainer_requires_a_loss_method() -> None:
    with pytest.raises(TypeError, match="loss"):
        Trainer(torch.nn.Linear(2, 2), None, None, TrainConfig())  # type: ignore[arg-type]


def test_example_dataset_pads_and_masks() -> None:
    examples = [([1, 2, 3, 4], [-100, -100, 3, 4]), ([5, 6], [-100, 6])]
    data = ExampleDataset(examples, block_size=8, pad_id=0)
    inputs, targets = data.sample(torch.Generator().manual_seed(0), 16)
    assert inputs.shape == targets.shape == (16, 3)
    for row_in, row_target in zip(inputs.tolist(), targets.tolist(), strict=True):
        assert (row_in, row_target) in (([1, 2, 3], [-100, 3, 4]), ([5, 0, 0], [6, -100, -100]))
    with pytest.raises(ValueError, match="does not fit"):
        ExampleDataset([(list(range(10)), list(range(10)))], block_size=8, pad_id=0)
    with pytest.raises(ValueError, match="same length"):
        ExampleDataset([([1, 2], [1])], block_size=8, pad_id=0)
    with pytest.raises(ValueError, match="at least one"):
        ExampleDataset([], block_size=8, pad_id=0)


def test_stream_dataset_targets_are_shifted_inputs() -> None:
    data = StreamDataset(list(range(100)), block_size=10)
    inputs, targets = data.sample(torch.Generator().manual_seed(0), 8)
    assert torch.equal(targets, inputs + 1)
    assert inputs.max() <= 98
    with pytest.raises(ValueError, match="shorter"):
        StreamDataset([1, 2, 3], block_size=10)


def test_checkpoint_file_is_plain_data(tokenizer: BPETokenizer, tmp_path: Path) -> None:
    trainer = _trainer(tokenizer, CONFIG)
    trainer.fit(until_step=2, checkpoint_path=tmp_path / "c.pt")
    checkpoint = Checkpoint.load(tmp_path / "c.pt")
    assert checkpoint.train_config == CONFIG.to_dict()
    assert json.dumps(checkpoint.model_config)
