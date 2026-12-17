"""The documentation must agree with the stored artefacts it quotes."""

import re
from pathlib import Path

import pytest

from scratchgpt.report import render_report

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = (ROOT / "README.md").read_text(encoding="utf-8")
COPIED_SECTIONS = (
    "Ablations",
    "Key-value cache",
    "Tool calling on the scratch model",
    "Quantisation",
    "Harness run (`evals run`)",
)


def _section(report: str, title: str) -> str:
    start = report.index(f"## {title}\n")
    end = report.find("\n## ", start + 1)
    return report[start : end if end != -1 else len(report)]


def test_results_report_matches_the_json_artefacts() -> None:
    stored = (RESULTS / "RESULTS.md").read_text(encoding="utf-8")
    assert render_report(RESULTS) == stored


@pytest.mark.parametrize("title", COPIED_SECTIONS)
def test_readme_tables_are_copied_from_the_report(title: str) -> None:
    section = _section((RESULTS / "RESULTS.md").read_text(encoding="utf-8"), title)
    rows = [line for line in section.splitlines() if line.startswith("| ")]
    assert len(rows) > 2
    missing = [row for row in rows if row not in README]
    assert not missing


def test_readme_demo_excerpt_comes_from_the_transcript() -> None:
    transcript = (ROOT / "docs" / "demo.txt").read_text(encoding="utf-8").splitlines()
    block = re.search(r"## Demo\n.*?```text\n(.*?)```", README, flags=re.DOTALL)
    assert block is not None
    excerpt = [line for line in block.group(1).splitlines() if line.strip()]
    assert len(excerpt) > 10
    assert all(line in transcript for line in excerpt)


def test_readme_separates_projected_from_measured() -> None:
    measured, projected = README.split("## Projected results (not yet measured)")
    assert "## Measured results" in measured
    assert "None of the following was run." in projected


def test_relative_links_resolve() -> None:
    for document in ("README.md", "DESIGN.md", "SPEC.md", "EXECUTION_PLAN.md"):
        text = (ROOT / document).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)#]+)\)", text):
            if not target.startswith(("http://", "https://")):
                assert (ROOT / target).exists(), f"{document}: {target}"
