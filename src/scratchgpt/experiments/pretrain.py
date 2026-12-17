"""The measured pre-training run: a few million parameters on the TinyStories slice."""

import logging
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch

from scratchgpt.config import ModelConfig, TrainConfig
from scratchgpt.data import StreamDataset, load_slice
from scratchgpt.experiments.common import (
    THREADS,
    Paths,
    hardware,
    load_manifest,
    tokenized_slice,
    write_json,
)
from scratchgpt.generate import SamplingConfig, generate
from scratchgpt.model import GPT
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall import generate_examples, serialize_call
from scratchgpt.train import JsonlSink, Trainer, plot_loss_curve, save_model, seed_everything

logger = logging.getLogger(__name__)

SAMPLE_PROMPTS = ("Once upon a time", "The little dog", "One day, a girl named Lily")


@dataclass(frozen=True)
class PretrainSettings:
    vocab_size: int = 4096
    tokenizer_bytes: int = 2_000_000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 192
    steps: int = 2500
    batch_size: int = 16
    learning_rate: float = 2e-3
    warmup_steps: int = 100
    eval_interval: int = 250
    eval_batches: int = 40
    seed: int = 0
    device: str = "mps"


def train_tokenizer(settings: PretrainSettings, paths: Paths) -> BPETokenizer:
    """BPE over the start of the story slice plus synthetic tool-call text.

    Tool-call text is included so that JSON punctuation and tool names get their
    own tokens; otherwise a call would be spelled almost byte by byte and would
    not fit the context of a small model. The pre-training corpus itself contains
    no tool calls, so the "before fine-tuning" numbers stay honest.
    """
    train_stories, _ = load_slice(paths.data)
    texts: list[str] = []
    used = 0
    for story in train_stories:
        if used >= settings.tokenizer_bytes:
            break
        texts.append(story)
        used += len(story)
    for example in generate_examples(3000, seed=settings.seed + 10_000):
        texts.append(" ".join(tool.name for tool in example.tools))
        texts.append(example.request)
        texts.append(serialize_call(example.call))
        if example.result and example.answer:
            texts.extend((example.result, example.answer))
    tokenizer = BPETokenizer.train(texts, settings.vocab_size)
    tokenizer.save(paths.tokenizer)
    return tokenizer


def run_pretrain(settings: PretrainSettings, paths: Paths) -> dict[str, Any]:
    torch.set_num_threads(THREADS)
    tokenizer = (
        BPETokenizer.load(paths.tokenizer)
        if paths.tokenizer.exists()
        else train_tokenizer(settings, paths)
    )
    train_ids, val_ids = tokenized_slice(tokenizer, paths)
    model_config = ModelConfig(
        vocab_size=len(tokenizer),
        block_size=settings.block_size,
        n_layer=settings.n_layer,
        n_head=settings.n_head,
        d_model=settings.d_model,
    )
    train_config = TrainConfig(
        max_steps=settings.steps,
        batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        warmup_steps=settings.warmup_steps,
        eval_interval=settings.eval_interval,
        eval_batches=settings.eval_batches,
        log_interval=10,
        seed=settings.seed,
        device=settings.device,
        num_threads=THREADS,
    )
    out_dir = paths.results / "pretrain"
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.unlink(missing_ok=True)
    seed_everything(settings.seed)
    model = GPT(model_config)
    sink = JsonlSink(metrics_path)
    trainer = Trainer(
        model,
        StreamDataset(train_ids, settings.block_size),
        StreamDataset(val_ids, settings.block_size),
        train_config,
        sinks=[sink],
        model_config=model_config.to_dict(),
    )
    summary = trainer.fit(checkpoint_path=paths.runs / "pretrain" / "checkpoint.pt")
    sink.close()
    model.to("cpu").eval()
    save_model(model, paths.pretrained, step=summary.step)

    title = (
        f"TinyStories slice, {model.num_parameters() / 1e6:.2f}M parameters, "
        f"{summary.step} steps, {settings.device}"
    )
    plot_loss_curve(metrics_path, out_dir / "loss_curve.png", title)
    samples = []
    sampling = SamplingConfig(temperature=0.8, top_k=50)
    stop = {tokenizer.special_id("<|endoftext|>")}
    for index, prompt in enumerate(SAMPLE_PROMPTS):
        ids = generate(
            model,
            tokenizer.encode(prompt),
            80,
            sampling,
            stop_ids=stop,
            generator=torch.Generator().manual_seed(settings.seed + index),
        )
        samples.append({"prompt": prompt, "completion": tokenizer.decode(ids), "seed": index})
    (out_dir / "samples.txt").write_text(
        "\n\n".join(f"[{s['prompt']}]{s['completion']}" for s in samples) + "\n", encoding="utf-8"
    )
    assert summary.val_loss is not None
    result = {
        "settings": asdict(settings),
        "hardware": hardware(settings.device),
        "dataset": load_manifest(paths).model_dump(),
        "parameters": model.num_parameters(),
        "vocab_size": len(tokenizer),
        "train_tokens": int(train_ids.numel()),
        "val_tokens": int(val_ids.numel()),
        "steps": summary.step,
        "tokens_seen": summary.tokens_seen,
        "epochs_over_slice": summary.tokens_seen / int(train_ids.numel()),
        "wall_seconds": round(summary.elapsed_seconds, 1),
        "final_train_loss": summary.train_loss,
        "final_val_loss": summary.val_loss,
        "val_perplexity": math.exp(summary.val_loss),
        "uniform_loss": math.log(len(tokenizer)),
        "samples": samples,
    }
    write_json(out_dir / "summary.json", result)
    return result
