"""Render `results/RESULTS.md` from the stored artefacts.

The README tables are copied from this file, so every number a reader sees can
be traced to a JSON artefact and regenerated with `make results`.
"""

from pathlib import Path
from typing import Any

from scratchgpt.experiments.common import read_json


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _hardware(info: dict[str, Any]) -> str:
    text = (
        f"{info['system']} {info['machine']}, PyTorch {info['torch']}, "
        f"device `{info['device']}`, {info['threads']} threads"
    )
    load = info.get("load_average_1m")
    if load is not None:
        text += f", one-minute load average {load} during the run (shared machine)"
    return text


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def pretrain_section(data: dict[str, Any]) -> str:
    settings = data["settings"]
    rows = [
        ["Parameters", f"{data['parameters']:,}"],
        ["Architecture", f"{settings['n_layer']} layers, {settings['n_head']} heads, "
                         f"width {settings['d_model']}, context {settings['block_size']}"],
        ["Vocabulary (BPE)", f"{data['vocab_size']:,}"],
        ["Training tokens in the slice", f"{data['train_tokens']:,}"],
        ["Steps x batch x context", f"{data['steps']} x {settings['batch_size']} x "
                                    f"{settings['block_size']}"],
        ["Tokens processed", f"{data['tokens_seen']:,} ({data['epochs_over_slice']:.1f} passes)"],
        ["Wall time", f"{data['wall_seconds'] / 60:.1f} min"],
        ["Final train loss (mean of last 50 steps)", f"{data['final_train_loss']:.3f}"],
        ["Final validation loss", f"{data['final_val_loss']:.3f}"],
        ["Validation perplexity", f"{data['val_perplexity']:.1f}"],
        ["Loss of a uniform guess, ln(vocab)", f"{data['uniform_loss']:.3f}"],
    ]  # fmt: skip
    samples = "\n".join(
        f"- **{s['prompt']}**{s['completion'].replace(chr(10), ' ')}" for s in data["samples"]
    )
    return (
        "## Pre-training run\n\n"
        f"Measured. Seed {settings['seed']}. {_hardware(data['hardware'])}.\n\n"
        + _table(["Quantity", "Value"], rows)
        + "\n\n![Loss curve](pretrain/loss_curve.png)\n\n"
        "Samples (temperature 0.8, top-k 50, 80 new tokens, seeds 0 to 2):\n\n" + samples + "\n"
    )


def ablation_section(data: dict[str, Any]) -> str:
    settings = data["settings"]
    seeds = [str(seed) for seed in settings["seeds"]]
    rows = [
        [
            row["variant"],
            f"{row['parameters'] / 1e6:.2f}M",
            *(f"{row['val_loss_by_seed'][seed]:.3f}" for seed in seeds),
            f"{row['val_loss_mean']:.3f}",
            f"{row['delta_vs_baseline']:+.3f}",
        ]
        for row in data["rows"]
    ]
    headers = ["Variant", "Parameters", *(f"Seed {s}" for s in seeds), "Mean", "Delta"]
    return (
        "## Ablations\n\n"
        f"Measured. Validation loss after {settings['steps']} steps of batch "
        f"{settings['batch_size']} x context {settings['block_size']}, same seeds and same data "
        f"order for every variant. {_hardware(data['hardware'])}. Largest gap between the two "
        f"seeds of one variant (the noise level): {data['noise_level']:.3f}.\n\n"
        + _table(headers, rows)
        + "\n"
    )


def kv_section(data: dict[str, Any]) -> str:
    rows = [
        [
            str(row["new_tokens"]),
            f"{row['uncached_tokens_per_s']:.0f}",
            f"{row['cached_tokens_per_s']:.0f}",
            f"{row['speedup']:.1f}x",
            "yes" if row["same_output"] else "NO",
        ]
        for row in data["rows"]
    ]
    return (
        "## Key-value cache\n\n"
        f"Measured. {data['parameters']:,} parameters, greedy decoding from a "
        f"{data['rows'][0]['prompt_tokens']}-token prompt, {data['statistic']}. "
        f"{_hardware(data['hardware'])}.\n\n"
        + _table(
            ["New tokens", "Uncached tok/s", "Cached tok/s", "Speed-up", "Identical output"], rows
        )
        + "\n"
    )


def toolcall_section(data: dict[str, Any]) -> str:
    settings = data["settings"]
    rows = [
        [
            row["stage"],
            str(row["step"]),
            row["decoding"],
            _pct(row["valid_json_rate"]),
            _pct(row["correct_tool_rate"]),
            _pct(row["correct_argument_rate"]),
        ]
        for row in data["rows"]
    ]
    lora = data["lora"]
    return (
        "## Tool calling on the scratch model\n\n"
        f"Measured. {data['model_parameters']:,}-parameter model, {settings['test_examples']} "
        f"held-out synthetic requests (no request string shared with the "
        f"{settings['train_examples']} training examples), {data['decoding']}. Fine-tuning: "
        f"{settings['steps']} steps of batch {settings['batch_size']}, seed {settings['seed']}, "
        f"device `{data['hardware']['device']}`; evaluation on the CPU. LoRA: rank "
        f"{settings['lora_rank']} on {lora['wrapped_modules']} matrices, "
        f"{lora['adapter_parameters']:,} trainable parameters.\n\n"
        + _table(
            ["Model", "Step", "Decoding", "Valid JSON", "Correct tool", "Correct arguments"], rows
        )
        + "\n"
    )


def quantization_section(data: dict[str, Any]) -> str:
    rows = [
        [
            row["variant"],
            f"{row['weight_bytes'] / 1e6:.2f} MB",
            f"{row['compression']:.2f}x",
            f"{row['val_loss']:.4f}",
            f"{row['val_loss_delta']:+.4f}",
            f"{row['tokens_per_s']:.0f}",
        ]
        for row in data["rows"]
    ]
    return (
        "## Quantisation\n\n"
        f"Measured. {data['parameters']:,}-parameter pre-trained model; validation loss on "
        f"{data['evaluation']}; decoding speed is {data['speed']}. "
        f"{_hardware(data['hardware'])}. Note: {data['note']}.\n\n"
        + _table(["Weights", "Size", "Compression", "Validation loss", "Delta", "Tokens/s"], rows)
        + "\n"
    )


def harness_section(data: dict[str, Any]) -> str:
    rows = []
    for label, summary in data.items():
        rate = summary["metrics"]["success_rate"]
        extra = summary.get("extra_metrics", {})
        rows.append(
            [
                label,
                str(summary["tasks"]),
                str(summary["trials"]),
                *(
                    _pct(extra[key]["mean"]) if key in extra else "n/a"
                    for key in ("valid_json", "correct_tool")
                ),
                f"{_pct(rate['mean'])} ({_pct(rate['ci_low'])} to {_pct(rate['ci_high'])})",
                f"{summary['metrics']['latency_ms']['p50']:.0f} ms",
            ]
        )
    return (
        "## Harness run (`evals run`)\n\n"
        "Measured through the portfolio evaluation harness on `evals/suites/toolcall`: 25 "
        "held-out requests, one model call each, success is an exact match on tool name and "
        "arguments (95 percent Wilson interval). Run names are `<checkpoint>-<decoding>`; "
        "`full` is the fully fine-tuned model and `lora` the merged LoRA fine-tune.\n\n"
        + _table(
            ["Run", "Tasks", "Trials", "Valid JSON", "Correct tool", "Success rate", "Latency p50"],
            rows,
        )
        + "\n"
    )


_SECTIONS = (
    ("pretrain/summary.json", pretrain_section),
    ("ablations/ablations.json", ablation_section),
    ("kv_cache/benchmark.json", kv_section),
    ("toolcall/metrics.json", toolcall_section),
    ("quantization/table.json", quantization_section),
)


def render_report(results: Path) -> str:
    parts = [
        "# Measured results\n\nGenerated by `scratchgpt report` from the JSON artefacts in this "
        "directory. Regenerate everything with `make results`.\n"
    ]
    for relative, render in _SECTIONS:
        path = results / relative
        if path.exists():
            parts.append(render(read_json(path)))
    harness = {
        path.parent.name: read_json(path)
        for path in sorted((results / "harness").glob("*/summary.json"))
    }
    if harness:
        parts.append(harness_section(harness))
    return "\n".join(parts)


def write_report(results: Path) -> Path:
    out = results / "RESULTS.md"
    out.write_text(render_report(results), encoding="utf-8")
    return out
