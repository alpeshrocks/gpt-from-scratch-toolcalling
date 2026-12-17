"""The offline demo, end to end: train, constrain, serve over HTTP, run the agent loop."""

from pathlib import Path

import pytest

from scratchgpt.demo import Toolbox, run_demo, train_demo_model


def test_toolbox_results_are_json_strings() -> None:
    toolbox = Toolbox()
    assert toolbox.execute("set_timer", {"minutes": 5}) == '{"status":"ok"}'
    assert toolbox.execute("read_file", {"path": "src/main.py"}) == '{"status":"ok"}'
    assert toolbox.execute("read_file", {"path": "missing.txt"}) == (
        '{"status":"error","reason":"not found"}'
    )
    assert [name for name, _ in toolbox.log] == ["set_timer", "read_file", "read_file"]


@pytest.mark.slow
def test_demo_runs_end_to_end(tmp_path: Path) -> None:
    lines: list[str] = []
    # A short training run keeps the test quick; the transcript shape is what is checked.
    model_path, tokenizer_path = train_demo_model(tmp_path / "demo", lines.append, steps=40)
    assert model_path.exists() and tokenizer_path.exists()
    (tmp_path / "toolcall").mkdir()
    model_path.rename(tmp_path / "toolcall" / "full.pt")
    tokenizer_path.rename(tmp_path / "tokenizer.json")
    run_demo(tmp_path, lines.append)
    transcript = "\n".join(lines)
    assert "Using the fine-tuned model" in transcript
    assert transcript.count("schema-valid: True by construction") == 2
    assert "GET /v1/models -> ['scratchgpt']" in transcript
    assert transcript.count("MODEL      tool_call ") == 4
    assert transcript.count("TOOL       {") == 4
    assert "Tool executions recorded by the toolbox: 4" in transcript
    assert lines[-1] == "Demo finished."
