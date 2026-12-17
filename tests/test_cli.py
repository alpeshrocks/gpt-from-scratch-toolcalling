"""End-to-end tests through the command-line interface, on the bundled corpus."""

import json
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from scratchgpt.cli import app
from scratchgpt.train import Checkpoint
from scratchgpt.train.metrics import read_metrics

runner = CliRunner()

MODEL = ["--n-layer", "2", "--n-head", "2", "--d-model", "32", "--block-size", "16",
         "--batch-size", "4", "--warmup-steps", "2", "--eval-interval", "5", "--threads", "1",
         "--device", "cpu", "--corpus", "bundled"]  # fmt: skip


def _invoke(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("cli")
    out = _invoke("tokenizer", "train", "--corpus", "bundled", "--vocab-size", "400",
                  "--out", str(root / "tokenizer.json"))  # fmt: skip
    assert "merges" in out
    return root


def test_train_then_sample(workspace: Path) -> None:
    run = workspace / "run"
    out = _invoke("train", "--out", str(run), "--tokenizer", str(workspace / "tokenizer.json"),
                  "--steps", "10", "--tensorboard", *MODEL)  # fmt: skip
    assert "step 10:" in out and "validation loss" in out
    assert (run / "loss_curve.png").exists() and (run / "model.pt").exists()
    records = read_metrics(run / "metrics.jsonl")
    assert [r["step"] for r in records if r["split"] == "val"] == [5, 10]
    assert any((run / "tensorboard").iterdir())
    text = _invoke("sample", "The little", "--checkpoint", str(run / "model.pt"), "--tokenizer",
                   str(workspace / "tokenizer.json"), "--max-new-tokens", "12", "--seed", "1")  # fmt: skip
    again = _invoke("sample", "The little", "--checkpoint", str(run / "model.pt"), "--tokenizer",
                    str(workspace / "tokenizer.json"), "--max-new-tokens", "12", "--seed", "1",
                    "--no-cache")  # fmt: skip
    assert text.startswith("The little") and text == again


def test_writing_checkpoints_does_not_change_the_result(workspace: Path) -> None:
    """Same command, same seed, same weights, whether or not checkpoints are written midway."""
    tokenizer = ["--tokenizer", str(workspace / "tokenizer.json")]
    plain, checkpointed = workspace / "plain", workspace / "checkpointed"
    _invoke("train", "--out", str(plain), *tokenizer, "--steps", "12", *MODEL)
    _invoke(
        "train", "--out", str(checkpointed), *tokenizer, "--steps", "12", "--checkpoint-interval",
        "6", *MODEL,
    )  # fmt: skip
    a = Checkpoint.load(plain / "checkpoint.pt").model_state
    b = Checkpoint.load(checkpointed / "checkpoint.pt").model_state
    assert Checkpoint.load(plain / "checkpoint.pt").step == 12
    assert all(torch.equal(a[name], b[name]) for name in a)


def test_resume_flag_continues_from_the_checkpoint(workspace: Path) -> None:
    """`train --resume` must end with the same weights as an uninterrupted run."""
    from scratchgpt.config import ModelConfig, TrainConfig
    from scratchgpt.data import StreamDataset, bundled_stories, encode_stories
    from scratchgpt.model import GPT
    from scratchgpt.tokenizer import BPETokenizer
    from scratchgpt.train import Trainer, seed_everything

    tokenizer_path = workspace / "tokenizer.json"
    straight = workspace / "straight12"
    _invoke("train", "--out", str(straight), "--tokenizer", str(tokenizer_path), "--steps", "12",
            *MODEL)  # fmt: skip

    # Reproduce the first 6 of those 12 steps in-process and leave a checkpoint behind.
    tokenizer = BPETokenizer.load(tokenizer_path)
    stories = bundled_stories()
    model_config = ModelConfig(vocab_size=len(tokenizer), block_size=16, n_layer=2, n_head=2,
                               d_model=32)  # fmt: skip
    config = TrainConfig(max_steps=12, batch_size=4, warmup_steps=2, eval_interval=5,
                         checkpoint_interval=500, learning_rate=2e-3, num_threads=1)  # fmt: skip
    seed_everything(0)
    trainer = Trainer(GPT(model_config),
                      StreamDataset(encode_stories(tokenizer, stories[:-2]), 16),
                      StreamDataset(encode_stories(tokenizer, stories[-2:]), 16), config,
                      model_config=model_config.to_dict())  # fmt: skip
    resumed = workspace / "resumed"
    trainer.fit(until_step=6, checkpoint_path=resumed / "checkpoint.pt")

    out = _invoke("train", "--out", str(resumed), "--tokenizer", str(tokenizer_path), "--steps",
                  "12", "--resume", *MODEL)  # fmt: skip
    assert "Resumed from step 6" in out
    a = Checkpoint.load(straight / "checkpoint.pt").model_state
    b = Checkpoint.load(resumed / "checkpoint.pt").model_state
    assert all(torch.equal(a[name], b[name]) for name in a)


def test_toolcall_generate_and_suite(tmp_path: Path) -> None:
    out = _invoke("toolcall", "generate", "--out", str(tmp_path / "data"), "--train", "50",
                  "--test", "10")  # fmt: skip
    assert "50 training and 10 test" in out
    lines = (tmp_path / "data" / "test.jsonl").read_text().splitlines()
    assert len(lines) == 10 and {"tools", "request", "call"} <= json.loads(lines[0]).keys()
    assert "26 files" in _invoke("toolcall", "suite", "--directory", str(tmp_path / "suite"))


def test_unknown_corpus_is_a_usage_error(workspace: Path) -> None:
    result = runner.invoke(app, ["tokenizer", "train", "--corpus", "wikipedia"])
    assert result.exit_code != 0 and "unknown corpus" in result.output


def test_report_renders_available_sections(tmp_path: Path) -> None:
    (tmp_path / "kv_cache").mkdir()
    payload = {
        "hardware": {"system": "S", "machine": "m", "torch": "2", "device": "cpu", "threads": 4},
        "parameters": 1234, "statistic": "median of 3 runs",
        "rows": [{"prompt_tokens": 8, "new_tokens": 32, "uncached_tokens_per_s": 100.0,
                  "cached_tokens_per_s": 250.0, "speedup": 2.5, "same_output": True}],
    }  # fmt: skip
    (tmp_path / "kv_cache" / "benchmark.json").write_text(json.dumps(payload))
    _invoke("report", "--results", str(tmp_path))
    text = (tmp_path / "RESULTS.md").read_text()
    assert "## Key-value cache" in text and "| 32 | 100 | 250 | 2.5x | yes |" in text
    assert "## Ablations" not in text
