"""Metric sinks (JSON Lines, optional TensorBoard) and the loss-curve artefact."""

import json
from pathlib import Path
from typing import Any, Protocol


class MetricSink(Protocol):
    def log(self, record: dict[str, Any]) -> None: ...

    def close(self) -> None: ...


class JsonlSink:
    """Append one JSON object per line; safe to reopen after a resumed run."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = path.open("a", encoding="utf-8")

    def log(self, record: dict[str, Any]) -> None:
        self._handle.write(json.dumps(record) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


class TensorBoardSink:
    """Scalar logging through `torch.utils.tensorboard` (extra: `tb`)."""

    def __init__(self, log_dir: Path) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise RuntimeError(
                "TensorBoard logging needs the optional dependency: uv sync --extra tb"
            ) from error
        self._writer = SummaryWriter(log_dir=str(log_dir))

    def log(self, record: dict[str, Any]) -> None:
        step = int(record["step"])
        split = str(record.get("split", "train"))
        for key, value in record.items():
            if key in ("step", "split") or not isinstance(value, int | float):
                continue
            self._writer.add_scalar(f"{split}/{key}", value, step)

    def close(self) -> None:
        self._writer.close()


def read_metrics(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def plot_loss_curve(metrics_path: Path, out_path: Path, title: str) -> None:
    """Render train and validation loss against step as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    records = read_metrics(metrics_path)
    train = [(r["step"], r["loss"]) for r in records if r.get("split") == "train"]
    val = [(r["step"], r["loss"]) for r in records if r.get("split") == "val"]
    figure, axis = plt.subplots(figsize=(7.0, 4.2), dpi=120)
    if train:
        axis.plot(*zip(*train, strict=True), label="train", linewidth=1.0, color="#4c72b0")
    if val:
        axis.plot(*zip(*val, strict=True), label="validation", marker="o", color="#c44e52")
    axis.set_xlabel("step")
    axis.set_ylabel("cross-entropy loss (nats per token)")
    axis.set_title(title)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path)
    plt.close(figure)
