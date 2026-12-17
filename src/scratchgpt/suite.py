"""Write the harness suite `evals/suites/toolcall` from the synthetic generator.

The suite is generated from a fixed seed and committed, so the harness and the
in-repository evaluation score the same kind of task. A test regenerates it and
compares it with the committed files.
"""

from pathlib import Path
from typing import Any

import yaml

from scratchgpt.toolcall.format import Example
from scratchgpt.toolcall.synth import generate_split

SUITE_NAME = "toolcall"
SUITE_TASKS = 25
SUITE_SEED = 0
CHECK = "scratchgpt.evals_adapter:check_tool_call"


def suite_examples() -> list[Example]:
    """The first 25 held-out requests of the split used by the tool-calling experiment."""
    _, test = generate_split(train_count=1, test_count=200, seed=SUITE_SEED)
    return test[:SUITE_TASKS]


def task_document(index: int, example: Example) -> dict[str, Any]:
    return {
        "id": f"toolcall-{index + 1:03d}",
        "category": example.call.name,
        "instruction": example.request,
        "grader": {
            "type": "programmatic",
            "config": {
                "check": CHECK,
                "expected": {"name": example.call.name, "arguments": example.call.arguments},
            },
        },
        "budget": {"max_steps": 1, "max_tokens": 1024, "max_seconds": 60.0},
        "metadata": {"tools": [tool.name for tool in example.tools]},
    }


def suite_document() -> dict[str, Any]:
    return {
        "name": SUITE_NAME,
        "description": (
            "Single-step tool calling on a closed universe of twelve synthetic tools. "
            "Each task offers three to five tools and is graded by exact match on the "
            "tool name and arguments."
        ),
        "budget": {"max_steps": 1, "max_tokens": 1024, "max_seconds": 60.0},
        "trials": 1,
    }


def write_suite(directory: Path) -> list[Path]:
    tasks_dir = directory / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    written = [directory / "suite.yaml"]
    written[0].write_text(yaml.safe_dump(suite_document(), sort_keys=False), encoding="utf-8")
    for index, example in enumerate(suite_examples()):
        document = task_document(index, example)
        path = tasks_dir / f"{document['id']}.yaml"
        path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
        written.append(path)
    return written
