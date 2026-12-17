"""The harness adapter: plain logic always, harness types only when installed."""

import asyncio
from pathlib import Path

import pytest
import yaml

from scratchgpt import evals_adapter
from scratchgpt.evals_adapter import grade_call, resolve_tools, run_step
from scratchgpt.model import GPT
from scratchgpt.suite import SUITE_TASKS, suite_examples, task_document, write_suite
from scratchgpt.tokenizer import BPETokenizer
from scratchgpt.toolcall import TOOL_UNIVERSE, ToolCaller, generate_split
from scratchgpt.train import save_model

SUITE_DIR = Path(__file__).resolve().parents[1] / "evals" / "suites" / "toolcall"


def test_grade_call_is_an_exact_match() -> None:
    expected = {"name": "set_timer", "arguments": {"minutes": 5}}
    assert grade_call(expected, "set_timer", {"minutes": 5}) == (
        True,
        {"valid_json": 1.0, "correct_tool": 1.0, "correct_arguments": 1.0},
    )
    assert grade_call(expected, "set_timer", {"minutes": 6})[1]["correct_arguments"] == 0.0
    assert grade_call(expected, "set_timer", {"minutes": 5, "label": "x"})[0] is False
    assert grade_call(expected, "set_timer", {"minutes": True})[0] is False
    wrong_tool = grade_call(expected, "read_file", {"minutes": 5})
    assert wrong_tool == (False, {"valid_json": 1.0, "correct_tool": 0.0, "correct_arguments": 0.0})
    assert grade_call(expected, None, None)[1]["valid_json"] == 0.0


def test_resolve_tools() -> None:
    assert resolve_tools(None) == list(TOOL_UNIVERSE)
    assert [t.name for t in resolve_tools(["read_file", "set_timer"])] == ["read_file", "set_timer"]
    with pytest.raises(ValueError, match="unknown tools: nope"):
        resolve_tools(["nope"])


def test_run_step_records_timing(tiny_model: GPT, tokenizer: BPETokenizer) -> None:
    ticks = iter([10.0, 10.25])
    record = run_step(ToolCaller(tiny_model, tokenizer), "Set a timer for 5 minutes.",
                      resolve_tools(["set_timer", "read_file"]), True,
                      clock=lambda: 1700000000.0, timer=lambda: next(ticks))  # fmt: skip
    assert record.started_at == 1700000000.0 and record.latency_ms == pytest.approx(250.0)
    assert record.output.parsed.schema_valid and record.output.constrained


def test_committed_suite_matches_the_generator(tmp_path: Path) -> None:
    written = write_suite(tmp_path)
    assert len(written) == SUITE_TASKS + 1
    committed = sorted(p.name for p in (SUITE_DIR / "tasks").glob("*.yaml"))
    assert committed == sorted(p.name for p in (tmp_path / "tasks").glob("*.yaml"))
    assert len(committed) == 25
    for name in ["suite.yaml", *(f"tasks/{n}" for n in committed)]:
        assert (SUITE_DIR / name).read_text() == (tmp_path / name).read_text(), name


def test_suite_tasks_are_held_out_and_well_formed() -> None:
    train, test = generate_split(2000, 200, seed=0)
    examples = suite_examples()
    assert examples == test[:25]
    assert not {e.request for e in examples} & {e.request for e in train}
    for index, example in enumerate(examples):
        document = yaml.safe_load(yaml.safe_dump(task_document(index, example)))
        assert document["id"] == f"toolcall-{index + 1:03d}"
        assert document["grader"]["config"]["check"] == "scratchgpt.evals_adapter:check_tool_call"
        expected = document["grader"]["config"]["expected"]
        assert expected["name"] in document["metadata"]["tools"]
        assert grade_call(expected, example.call.name, example.call.arguments)[0]
    assert yaml.safe_load((SUITE_DIR / "suite.yaml").read_text())["name"] == "toolcall"


def test_missing_harness_is_reported_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evals_adapter, "HARNESS_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="agent-eval-harness is not installed"):
        evals_adapter.make_agent()


@pytest.mark.integration
def test_agent_and_check_through_harness_types(
    tiny_model: GPT, tokenizer: BPETokenizer, tmp_path: Path
) -> None:
    agent_evals = pytest.importorskip("agent_evals")
    tokenizer.save(tmp_path / "tokenizer.json")
    save_model(tiny_model, tmp_path / "model.pt")
    agent = evals_adapter.make_agent(str(tmp_path / "model.pt"), str(tmp_path / "tokenizer.json"))
    assert isinstance(agent, agent_evals.Agent) and agent.name == "scratchgpt-constrained"
    with pytest.raises(FileNotFoundError, match="make results"):
        evals_adapter.make_agent(str(tmp_path / "absent.pt"), str(tmp_path / "tokenizer.json"))

    document = yaml.safe_load((SUITE_DIR / "tasks" / "toolcall-001.yaml").read_text())
    spec = agent_evals.types.Task.model_validate(document)
    task = agent_evals.PreparedTask(spec=spec, workdir=tmp_path, trial=0, seed=0)
    trajectory = asyncio.run(agent.run(task))
    assert trajectory.task_id == "toolcall-001" and trajectory.stop_reason == "completed"
    kinds = [event.kind for event in trajectory.events]
    assert kinds == ["model_call", "tool_call"]
    assert trajectory.usage.output_tokens > 0 and trajectory.usage.cost_usd == 0.0
    grade = evals_adapter.check_tool_call(task, trajectory, spec.grader.config)
    assert set(grade.metrics) == {"valid_json", "correct_tool", "correct_arguments"}
    assert grade.metrics["valid_json"] == 1.0
    assert grade.passed == (grade.metrics["correct_arguments"] == 1.0)

    free = evals_adapter.ScratchToolAgent(agent.caller, constrained=False)
    junk = asyncio.run(free.run(task))
    assert [event.kind for event in junk.events] == ["model_call", "error"]
    assert not evals_adapter.check_tool_call(task, junk, spec.grader.config).passed


@pytest.mark.integration
def test_suite_loads_in_the_harness() -> None:
    agent_evals = pytest.importorskip("agent_evals")
    suite = agent_evals.load_suite(SUITE_DIR)
    assert suite.name == "toolcall" and len(suite.tasks) == 25
