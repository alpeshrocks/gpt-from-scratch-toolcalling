"""Training loop, optimiser groups, checkpoints and metrics."""

from scratchgpt.train.checkpoint import Checkpoint, load_model, save_model
from scratchgpt.train.metrics import JsonlSink, MetricSink, TensorBoardSink, plot_loss_curve
from scratchgpt.train.optim import lr_at, param_groups
from scratchgpt.train.trainer import Trainer, TrainSummary, autocast_for, seed_everything

__all__ = [
    "Checkpoint",
    "JsonlSink",
    "MetricSink",
    "TensorBoardSink",
    "TrainSummary",
    "Trainer",
    "autocast_for",
    "load_model",
    "lr_at",
    "param_groups",
    "plot_loss_curve",
    "save_model",
    "seed_everything",
]
