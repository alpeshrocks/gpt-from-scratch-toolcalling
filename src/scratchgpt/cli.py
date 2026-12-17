"""Command-line interface."""

import json
import logging
from pathlib import Path
from typing import Annotated

import torch
import typer

from scratchgpt.cli_experiments import experiment_app
from scratchgpt.config import ModelConfig, TrainConfig
from scratchgpt.data import (
    StreamDataset,
    bundled_stories,
    fetch_tinystories,
    load_slice,
    tokenize_stories,
)
from scratchgpt.experiments.common import pick_device
from scratchgpt.generate import SamplingConfig, generate
from scratchgpt.model import GPT
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.train import (
    JsonlSink,
    MetricSink,
    TensorBoardSink,
    Trainer,
    load_model,
    plot_loss_curve,
    save_model,
    seed_everything,
)

app = typer.Typer(no_args_is_help=True, add_completion=False, help="A GPT written from scratch.")
data_app = typer.Typer(no_args_is_help=True, help="Corpora.")
tokenizer_app = typer.Typer(no_args_is_help=True, help="Byte-pair-encoding tokenizer.")
toolcall_app = typer.Typer(no_args_is_help=True, help="Synthetic tool-calling data.")
app.add_typer(data_app, name="data")
app.add_typer(tokenizer_app, name="tokenizer")
app.add_typer(toolcall_app, name="toolcall")
app.add_typer(experiment_app, name="experiment")

DataDir = Annotated[Path, typer.Option(help="Cache directory for the TinyStories slice.")]


@app.callback()
def _configure(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(message)s",
        datefmt="%H:%M:%S",
    )


def _stories(corpus: str, data_dir: Path) -> tuple[list[str], list[str]]:
    if corpus == "bundled":
        stories = bundled_stories()
        return stories[:-2], stories[-2:]
    if corpus == "tinystories":
        return load_slice(data_dir)
    raise typer.BadParameter(f"unknown corpus {corpus!r}; use tinystories or bundled")


@data_app.command("fetch")
def data_fetch(
    data_dir: DataDir = Path("data/cache"),
    train_bytes: int = 8_000_000,
    val_bytes: int = 400_000,
    force: bool = False,
) -> None:
    """Stream a pinned slice of TinyStories from the Hugging Face Hub (needs the network)."""
    manifest = fetch_tinystories(data_dir, train_bytes, val_bytes, force=force)
    print(json.dumps(manifest.model_dump(), indent=2))


@tokenizer_app.command("train")
def tokenizer_train(
    out: Path = Path("runs/tokenizer.json"),
    vocab_size: int = 4096,
    corpus: str = "tinystories",
    data_dir: DataDir = Path("data/cache"),
    max_bytes: int = 2_000_000,
) -> None:
    """Train a BPE tokenizer on story text."""
    train, _ = _stories(corpus, data_dir)
    texts, used = [], 0
    for story in train:
        if used >= max_bytes:
            break
        texts.append(story)
        used += len(story)
    tokenizer = BPETokenizer.train(texts, vocab_size)
    tokenizer.save(out)
    print(f"Saved {len(tokenizer)} tokens ({len(tokenizer.merges)} merges) to {out}")


@app.command()
def train(
    out: Annotated[Path, typer.Option(help="Run directory.")] = Path("runs/train"),
    tokenizer_path: Annotated[Path, typer.Option("--tokenizer")] = Path("runs/tokenizer.json"),
    corpus: str = "tinystories",
    data_dir: DataDir = Path("data/cache"),
    steps: int = 2500,
    batch_size: int = 16,
    grad_accum: int = 1,
    block_size: int = 256,
    n_layer: int = 6,
    n_head: int = 6,
    d_model: int = 192,
    pos: str = "rotary",
    norm: str = "rmsnorm",
    dropout: float = 0.0,
    learning_rate: float = 2e-3,
    warmup_steps: int = 100,
    eval_interval: int = 250,
    checkpoint_interval: int = 500,
    seed: int = 0,
    device: str = "auto",
    amp: bool = False,
    threads: int = 4,
    resume: Annotated[bool, typer.Option(help="Continue from the run's checkpoint.")] = False,
    tensorboard: Annotated[bool, typer.Option(help="Also log to TensorBoard.")] = False,
) -> None:
    """Pre-train a model; with --resume, continue exactly where the checkpoint stopped."""
    tokenizer = BPETokenizer.load(tokenizer_path)
    train_stories, val_stories = _stories(corpus, data_dir)
    model_config = ModelConfig(
        vocab_size=len(tokenizer),
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        d_model=d_model,
        dropout=dropout,
        pos=pos,  # type: ignore[arg-type]
        norm=norm,  # type: ignore[arg-type]
    )
    train_config = TrainConfig(
        max_steps=steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        eval_interval=eval_interval,
        checkpoint_interval=checkpoint_interval,
        seed=seed,
        device=pick_device(device),
        amp=amp,
        num_threads=threads,
    )
    checkpoint = out / "checkpoint.pt"
    metrics = out / "metrics.jsonl"
    if not resume:
        metrics.unlink(missing_ok=True)
    seed_everything(seed)
    model = GPT(model_config)
    sinks: list[MetricSink] = [JsonlSink(metrics)]
    if tensorboard:
        sinks.append(TensorBoardSink(out / "tensorboard"))
    trainer = Trainer(
        model,
        StreamDataset(tokenize_stories(tokenizer, train_stories), block_size),
        StreamDataset(tokenize_stories(tokenizer, val_stories), block_size),
        train_config,
        sinks=sinks,
        model_config=model_config.to_dict(),
    )
    if resume:
        trainer.load_checkpoint(checkpoint)
        print(f"Resumed from step {trainer.step}")
    summary = trainer.fit(checkpoint_path=checkpoint)
    for sink in sinks:
        sink.close()
    save_model(model.to("cpu"), out / "model.pt", step=summary.step)
    plot_loss_curve(metrics, out / "loss_curve.png", f"{model.num_parameters():,} parameters")
    val = "n/a" if summary.val_loss is None else f"{summary.val_loss:.4f}"
    print(
        f"step {summary.step}: train loss {summary.train_loss:.4f}, validation loss {val}, "
        f"{model.num_parameters():,} parameters, {summary.elapsed_seconds:.1f} s"
    )


@app.command()
def sample(
    prompt: Annotated[str, typer.Argument(help="Text to continue.")] = "Once upon a time",
    checkpoint: Path = Path("runs/pretrain/model.pt"),
    tokenizer_path: Annotated[Path, typer.Option("--tokenizer")] = Path("runs/tokenizer.json"),
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: Annotated[int | None, typer.Option()] = 50,
    top_p: Annotated[float | None, typer.Option()] = None,
    seed: int = 0,
    cache: Annotated[bool, typer.Option(help="Use the key-value cache.")] = True,
) -> None:
    """Sample a continuation from a checkpoint."""
    torch.set_num_threads(4)
    tokenizer = BPETokenizer.load(tokenizer_path)
    model = load_model(checkpoint, "cpu")
    ids = generate(
        model,
        tokenizer.encode(prompt) or [tokenizer.special_id("<|endoftext|>")],
        max_new_tokens,
        SamplingConfig(temperature=temperature, top_k=top_k, top_p=top_p),
        use_cache=cache,
        stop_ids={tokenizer.special_id("<|endoftext|>")},
        generator=torch.Generator().manual_seed(seed),
    )
    print(prompt + tokenizer.decode(ids))


@toolcall_app.command("generate")
def toolcall_generate(
    out: Path = Path("data/toolcall"), train: int = 8000, test: int = 200, seed: int = 0
) -> None:
    """Write the synthetic function-calling dataset as JSON Lines."""
    from scratchgpt.toolcall import generate_split

    train_set, test_set = generate_split(train, test, seed)
    out.mkdir(parents=True, exist_ok=True)
    for name, examples in (("train", train_set), ("test", test_set)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for example in examples:
                handle.write(example.model_dump_json() + "\n")
    print(f"Wrote {len(train_set)} training and {len(test_set)} test examples to {out}")


@toolcall_app.command("suite")
def toolcall_suite(directory: Path = Path("evals/suites/toolcall")) -> None:
    """Regenerate the 25-task harness suite from the fixed seed."""
    from scratchgpt.suite import write_suite

    print(f"Wrote {len(write_suite(directory))} files to {directory}")


@app.command("lora-external")
def lora_external(
    model_id: Annotated[str, typer.Option("--model")] = "Qwen/Qwen2.5-1.5B-Instruct",
    dataset: Annotated[str, typer.Option(help="glaive or synthetic")] = "glaive",
    limit: int = 20_000,
    eval_examples: Annotated[
        int, typer.Option(help="Held-out examples scored before and after.")
    ] = 200,
    steps: int = 2000,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 2e-4,
    rank: int = 16,
    alpha: float = 32.0,
    max_tokens: int = 1024,
    device: str = "auto",
    amp: bool = True,
    seed: int = 0,
    out: Path = Path("runs/lora_external"),
) -> None:
    """LoRA fine-tune of an open-weight model on a function-calling dataset (extras: hf, data).

    Not run in this build: it downloads several gigabytes and needs a GPU.
    """
    from scratchgpt.experiments.common import hardware, write_json
    from scratchgpt.lora_external import (
        encode_examples,
        evaluate_external,
        finetune_with_lora,
        load_hf_causal_lm,
        save_adapter,
    )
    from scratchgpt.toolcall import generate_examples
    from scratchgpt.toolcall.glaive import GLAIVE_REVISION, load_glaive

    if dataset == "glaive":
        examples, skipped = load_glaive(limit + eval_examples)
        print(f"Loaded {len(examples)} examples ({skipped} unparseable calls skipped)")
    elif dataset == "synthetic":
        examples = generate_examples(limit + eval_examples, seed)
    else:
        raise typer.BadParameter("dataset must be glaive or synthetic")
    held_out, examples = examples[:eval_examples], examples[eval_examples:]
    model, encode, decode, end_id, pad_id = load_hf_causal_lm(model_id)
    resolved = pick_device(device)
    before = evaluate_external(model.to(resolved), held_out, encode, decode, end_id)
    print(f"Before: {before.to_dict()}")
    encoded = encode_examples(examples, encode, end_id, max_tokens)
    config = TrainConfig(
        max_steps=steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        learning_rate=learning_rate,
        warmup_steps=min(100, steps // 10),
        weight_decay=0.0,
        eval_interval=max(1, steps // 10),
        seed=seed,
        device=resolved,
        amp=amp,
    )
    sink = JsonlSink(out / "metrics.jsonl")
    result = finetune_with_lora(
        model, encoded, pad_id, config, rank, alpha, max_tokens=max_tokens, sinks=[sink]
    )
    sink.close()
    save_adapter(
        result,
        out / "adapter.pt",
        {"model": model_id, "dataset": dataset, "dataset_revision": GLAIVE_REVISION, "rank": rank},
    )
    after = evaluate_external(model, held_out, encode, decode, end_id)
    print(f"After: {after.to_dict()}")
    write_json(
        Path("results/external/metrics.json"),
        {
            "model": model_id,
            "dataset": dataset,
            "hardware": hardware(resolved),
            "trainable_parameters": result.trainable_parameters,
            "total_parameters": result.total_parameters,
            "steps": steps,
            "decoding": "greedy, unconstrained",
            "before": before.to_dict(),
            "after": after.to_dict(),
        },
    )
    print(
        f"Trained {result.trainable_parameters:,} of {result.total_parameters:,} parameters; "
        f"final loss {result.summary.train_loss:.4f}; adapter saved to {out / 'adapter.pt'}"
    )


@app.command()
def serve(
    checkpoint: Path = Path("runs/toolcall/full.pt"),
    tokenizer_path: Annotated[Path, typer.Option("--tokenizer")] = Path("runs/tokenizer.json"),
    host: str = "127.0.0.1",
    port: int = 8000,
    model_name: str = "scratchgpt",
) -> None:
    """Serve an OpenAI-compatible Chat Completions endpoint."""
    import uvicorn

    from scratchgpt.serve import create_app
    from scratchgpt.toolcall import ToolCaller

    torch.set_num_threads(4)
    caller = ToolCaller(load_model(checkpoint, "cpu"), BPETokenizer.load(tokenizer_path))
    uvicorn.run(create_app(caller, model_name), host=host, port=port, log_level="info")


@app.command()
def demo(runs: Path = Path("runs")) -> None:
    """Offline end-to-end demo: constrained tool calls and an agent loop over HTTP."""
    from scratchgpt.demo import run_demo

    run_demo(runs, print)


@app.command()
def report(results: Path = Path("results")) -> None:
    """Render results/RESULTS.md from the stored artefacts."""
    from scratchgpt.report import write_report

    print(f"Wrote {write_report(results)}")


def main() -> None:
    app()
