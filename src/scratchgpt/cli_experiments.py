"""`scratchgpt experiment ...`: the commands behind `make results`."""

from pathlib import Path
from typing import Annotated

import typer

from scratchgpt.experiments.common import Paths, pick_device

experiment_app = typer.Typer(no_args_is_help=True, help="Measured experiments (make results).")

Device = Annotated[str, typer.Option(help="cpu, mps, cuda or auto.")]
Runs = Annotated[Path, typer.Option(help="Checkpoints and caches (not in git).")]
Results = Annotated[Path, typer.Option(help="Result artefacts (in git).")]
Data = Annotated[Path, typer.Option(help="TinyStories slice cache.")]


def _paths(data: Path, runs: Path, results: Path) -> Paths:
    return Paths(data=data, runs=runs, results=results)


@experiment_app.command("pretrain")
def pretrain(
    steps: int = 2500,
    seed: int = 0,
    device: Device = "auto",
    data: Data = Path("data/cache"),
    runs: Runs = Path("runs"),
    results: Results = Path("results"),
) -> None:
    """Train the tokenizer if needed, then run the measured pre-training run."""
    from scratchgpt.experiments.pretrain import PretrainSettings, run_pretrain

    settings = PretrainSettings(steps=steps, seed=seed, device=pick_device(device))
    result = run_pretrain(settings, _paths(data, runs, results))
    print(
        f"{result['parameters']:,} parameters, {result['steps']} steps, "
        f"train loss {result['final_train_loss']:.4f}, validation loss "
        f"{result['final_val_loss']:.4f}, {result['wall_seconds']} s"
    )


@experiment_app.command("ablations")
def ablations(
    steps: int = 300,
    device: Device = "auto",
    data: Data = Path("data/cache"),
    runs: Runs = Path("runs"),
    results: Results = Path("results"),
) -> None:
    """Position, normalisation and size ablations at equal steps and seeds."""
    from scratchgpt.experiments.ablations import AblationSettings, run_ablations

    settings = AblationSettings(steps=steps, device=pick_device(device))
    result = run_ablations(settings, _paths(data, runs, results))
    for row in result["rows"]:
        print(f"{row['variant']:<34} {row['val_loss_mean']:.4f} ({row['delta_vs_baseline']:+.4f})")
    print(f"noise level between seeds: {result['noise_level']:.4f}")


@experiment_app.command("kv-cache")
def kv_cache(
    repeats: int = 5,
    data: Data = Path("data/cache"),
    runs: Runs = Path("runs"),
    results: Results = Path("results"),
) -> None:
    """Cached versus uncached decoding throughput."""
    from scratchgpt.experiments.kv_cache import run_kv_benchmark

    result = run_kv_benchmark(_paths(data, runs, results), repeats)
    for row in result["rows"]:
        print(
            f"{row['new_tokens']:>4} tokens: uncached {row['uncached_tokens_per_s']:.0f}/s, "
            f"cached {row['cached_tokens_per_s']:.0f}/s, speed-up {row['speedup']:.1f}x"
        )


@experiment_app.command("toolcall")
def toolcall(
    steps: int = 600,
    seed: int = 0,
    device: Device = "auto",
    data: Data = Path("data/cache"),
    runs: Runs = Path("runs"),
    results: Results = Path("results"),
) -> None:
    """Fine-tune for tool calling and score with and without constrained decoding."""
    from scratchgpt.experiments.toolcall import ToolcallSettings, run_toolcall

    settings = ToolcallSettings(steps=steps, seed=seed, device=pick_device(device))
    result = run_toolcall(settings, _paths(data, runs, results))
    for row in result["rows"]:
        print(
            f"{row['stage']:<38} step {row['step']:>5} {row['decoding']:<13} "
            f"valid {row['valid_json_rate']:.3f} tool {row['correct_tool_rate']:.3f} "
            f"arguments {row['correct_argument_rate']:.3f}"
        )


@experiment_app.command("quantize")
def quantize(
    data: Data = Path("data/cache"),
    runs: Runs = Path("runs"),
    results: Results = Path("results"),
) -> None:
    """8-bit and 4-bit quantisation table."""
    from scratchgpt.experiments.quantization import run_quantization

    result = run_quantization(_paths(data, runs, results))
    for row in result["rows"]:
        print(
            f"{row['variant']:<28} {row['weight_bytes'] / 1e6:6.2f} MB "
            f"loss {row['val_loss']:.4f} ({row['val_loss_delta']:+.4f})"
        )
