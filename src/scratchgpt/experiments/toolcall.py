"""Tool-calling experiment on the scratch model.

Three ways of getting a tool-calling model, all scored on the same held-out
requests with and without constrained decoding:

1. the pre-trained model with no fine-tuning (the "before" row),
2. full fine-tuning of the pre-trained model, scored at several checkpoints,
3. LoRA fine-tuning of the pre-trained model (adapters only),

plus a control that trains the same architecture on the synthetic data from
random initialisation, to show how much the pre-training contributes.
"""

import copy
import json
import logging
from dataclasses import asdict, dataclass
from typing import Any

import torch

from scratchgpt.config import TrainConfig
from scratchgpt.data import ExampleDataset
from scratchgpt.experiments.common import THREADS, Paths, hardware, write_json
from scratchgpt.lora import apply_lora, count_lora_parameters, lora_state_dict, strip_lora
from scratchgpt.model import GPT
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall import (
    Example,
    ToolCaller,
    encode_example,
    evaluate_tool_calling,
    generate_split,
)
from scratchgpt.train import Trainer, load_model, save_model, seed_everything

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolcallSettings:
    train_examples: int = 8000
    test_examples: int = 200
    steps: int = 600
    batch_size: int = 32
    learning_rate: float = 1e-3
    lora_learning_rate: float = 3e-3
    lora_rank: int = 16
    lora_alpha: float = 32.0
    warmup_steps: int = 50
    checkpoints: tuple[int, ...] = (50, 150, 300)
    seed: int = 0
    device: str = "mps"


class _Scorer:
    def __init__(self, tokenizer: BPETokenizer, test: list[Example]) -> None:
        self.tokenizer = tokenizer
        self.test = test
        self.rows: list[dict[str, Any]] = []
        self.failures: list[dict[str, Any]] = []

    def score(self, model: GPT, stage: str, step: int, trainable: int) -> None:
        """Evaluate a CPU copy of the model in both decoding modes."""
        snapshot = copy.deepcopy(model).to("cpu").eval()
        caller = ToolCaller(snapshot, self.tokenizer)
        for constrained in (False, True):
            metrics, failures = evaluate_tool_calling(caller, self.test, constrained)
            decoding = "constrained" if constrained else "unconstrained"
            self.rows.append(
                {
                    "stage": stage,
                    "step": step,
                    "decoding": decoding,
                    "trainable_parameters": trainable,
                    **metrics.to_dict(),
                }
            )
            self.failures.extend({"stage": stage, "step": step, **f} for f in failures[:5])
            logger.info(
                "%s step %d %s: valid %.3f tool %.3f arguments %.3f",
                stage,
                step,
                decoding,
                metrics.valid_json_rate,
                metrics.correct_tool_rate,
                metrics.correct_argument_rate,
            )


def _finetune(
    model: GPT,
    data: ExampleDataset,
    settings: ToolcallSettings,
    learning_rate: float,
    stage: str,
    scorer: _Scorer,
    checkpoints: tuple[int, ...],
) -> float:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config = TrainConfig(
        max_steps=settings.steps,
        batch_size=settings.batch_size,
        learning_rate=learning_rate,
        warmup_steps=settings.warmup_steps,
        eval_interval=0,
        seed=settings.seed,
        device=settings.device,
        num_threads=THREADS,
    )
    trainer = Trainer(model, data, None, config)

    def on_step(current: Trainer) -> None:
        if current.step in checkpoints:
            scorer.score(model, stage, current.step, trainable)

    summary = trainer.fit(on_step=on_step)
    scorer.score(model, stage, summary.step, trainable)
    return summary.elapsed_seconds


def run_toolcall(settings: ToolcallSettings, paths: Paths) -> dict[str, Any]:
    torch.set_num_threads(THREADS)
    tokenizer = BPETokenizer.load(paths.tokenizer)
    train, test = generate_split(settings.train_examples, settings.test_examples, settings.seed)
    pretrained = load_model(paths.pretrained, "cpu")
    data = ExampleDataset(
        [encode_example(tokenizer, example) for example in train],
        pretrained.config.block_size,
        tokenizer.special_id("<|pad|>"),
    )
    scorer = _Scorer(tokenizer, test)
    seconds: dict[str, float] = {}

    scorer.score(pretrained, "pre-trained, no fine-tuning", 0, 0)

    seed_everything(settings.seed)
    full = load_model(paths.pretrained, "cpu")
    seconds["full fine-tune"] = _finetune(
        full, data, settings, settings.learning_rate, "full fine-tune", scorer, settings.checkpoints
    )
    save_model(full.to("cpu"), paths.finetuned, step=settings.steps)

    seed_everything(settings.seed)
    adapted = load_model(paths.pretrained, "cpu")
    wrapped = apply_lora(adapted, settings.lora_rank, settings.lora_alpha)
    adapter_parameters = count_lora_parameters(adapted)
    seconds["LoRA fine-tune"] = _finetune(
        adapted, data, settings, settings.lora_learning_rate, "LoRA fine-tune", scorer, ()
    )
    adapter_path = paths.runs / "toolcall" / "lora_adapter.pt"
    torch.save(lora_state_dict(adapted), adapter_path)
    strip_lora(adapted)
    save_model(adapted.to("cpu"), paths.runs / "toolcall" / "lora_merged.pt", step=settings.steps)

    seed_everything(settings.seed)
    scratch = GPT(pretrained.config)
    seconds["no pre-training"] = _finetune(
        scratch,
        data,
        settings,
        settings.learning_rate,
        "synthetic data only, no pre-training",
        scorer,
        (),
    )

    out_dir = paths.results / "toolcall"
    result = {
        "settings": {**asdict(settings), "checkpoints": list(settings.checkpoints)},
        "hardware": {**hardware(settings.device), "evaluation_device": "cpu"},
        "model_parameters": pretrained.num_parameters(),
        "lora": {
            "wrapped_modules": len(wrapped),
            "adapter_parameters": adapter_parameters,
            "adapter_file_bytes": adapter_path.stat().st_size,
        },
        "train_seconds": {k: round(v, 1) for k, v in seconds.items()},
        "decoding": "greedy; at most 96 new tokens",
        "rows": scorer.rows,
    }
    write_json(out_dir / "metrics.json", result)
    with (out_dir / "failures.jsonl").open("w", encoding="utf-8") as handle:
        for failure in scorer.failures:
            handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
    return result
