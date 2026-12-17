# Execution plan

Milestones are ordered. Each has a verification command. The status column is
updated at the end of the build to reflect what was actually completed.

| # | Milestone | Deliverables | Verification | Status |
| --- | --- | --- | --- | --- |
| 0 | Specification | `SPEC.md`, this file | Files present | Done |
| 1 | Scaffold | `pyproject.toml`, lock file, ruff, mypy, pytest, Makefile, CI, Dockerfile, pre-commit | `uv sync && make check` | Done. Gates pass; the Docker image was not built (no daemon available) |
| 2 | Tokenizer | `tokenizer.py` with special tokens, save and load | `uv run pytest tests/test_tokenizer.py` | Done |
| 3 | Model | RMSNorm, rotary embeddings, attention with cache, blocks, tied head, ablation switches | `uv run pytest tests/test_model.py` | Done |
| 4 | Training loop | Parameter groups, schedule, clipping, accumulation, AMP, checkpoints, exact resumption, metrics, curve | `uv run pytest tests/test_trainer.py tests/test_optim.py` | Done |
| 5 | Inference | Temperature, top-k, top-p, key-value cache, benchmark | `uv run pytest tests/test_generate.py` | Done |
| 6 | Data | TinyStories streaming slice with pinned revision, bundled corpus | `uv run pytest tests/test_data.py` | Done. The network test is skipped unless `SCRATCHGPT_NETWORK_TESTS=1` |
| 7 | LoRA | Adapters with merge and unmerge; external-model script on a stand-in | `uv run pytest tests/test_lora.py tests/test_lora_external.py` | Done. Not run on real open-weight weights (projected) |
| 8 | Tool-call format and data | Strict format, synthetic generator, public-dataset loader | `uv run pytest tests/test_toolcall_*.py` | Done. Public dataset verified on the web, not downloaded |
| 9 | Constrained decoding | Schema compiler, automaton, token lifting, budget guarantee | `uv run pytest tests/test_constrain_*.py` | Done |
| 10 | Quantisation | 8-bit and 4-bit weight quantisation | `uv run pytest tests/test_quantize.py` | Done |
| 11 | Server | FastAPI Chat Completions endpoint with tools | `uv run pytest tests/test_server.py` | Done |
| 12 | Measured results | Pre-training, ablations, cache benchmark, tool-calling tables, quantisation table | `make results` | Done at reduced scale: ablations at 300 steps with a smaller second size; fine-tunes at 600 steps |
| 13 | Demo | `scratchgpt demo`, `docs/demo.txt` | `make demo` | Done |
| 14 | Documentation | `README.md`, `DESIGN.md`, attribution | Manual read against `results/` | Done |
| 15 | Harness integration | Adapter, 25-task suite, run through `evals run` | `make harness` | Done. Four runs through `evals run`, summaries in `results/harness/` |

## Compute budget (Apple M3, at most 4 threads, shared machine)

Actual times are taken from the stored artefacts (`results/pretrain/summary.json`,
`results/ablations/ablations.json`, `results/toolcall/metrics.json`).

| Run | Planned budget | Actual |
| --- | --- | --- |
| Pre-training (3.4 million parameters, TinyStories slice) | about 6 minutes | 14.9 minutes (891.5 s) under heavy shared load |
| Ablations (4 variants, 2 seeds, small model) | about 6 minutes | about 6.2 minutes of training (mean per run 64.4, 54.8, 49.7 and 16.5 s, two seeds each), after cutting the plan from 500 to 300 steps |
| Tool-calling fine-tunes (full, LoRA, no-pre-training control) | about 6 minutes | about 6.3 minutes (198.4, 94.0 and 83.3 s), after cutting the plan from 1,000 to 600 steps |
| Evaluation, benchmarks, quantisation | about 5 minutes | Not timed as a whole |

Training total: about 27 minutes against a budget of roughly 25.

## Deviations from the plan

- The pre-training run took two and a half times its planned wall time, so the
  ablation step count was reduced and the second model size was made smaller
  (width 64, 2 layers) instead of larger.
- The timing benchmarks were rewritten (one warm-up, alternating variants) after
  the first version produced numbers dominated by warm-up and machine load, and
  were then run again.
- The harness target runs four configurations (full and LoRA fine-tune, with and
  without the decoder) instead of two, because the fully fine-tuned model
  saturates the 25-task suite.
- Added `scripts/run_with_codeagent.sh` (`make sibling`): a real run of the
  sibling coding agent against `scratchgpt serve`, stored as a failure case.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Pure-Python BPE training is slow | Word-frequency table with an inverted pair index and incremental count updates; train on a capped sample |
| Seven other builds share the CPU, so timings are noisy | Thread cap of 4; benchmarks report medians over repeats and state the conditions; loss numbers do not depend on timing |
| MPS is not bit-deterministic | Reproducibility tests run on CPU; the README states which device produced each number |
| A model of a few million parameters may not learn tool calls in minutes | Compact prompt format, closed synthetic tool universe, metrics reported honestly at several fine-tuning checkpoints |
| Constrained decoding could dead-end or run out of tokens | Every state tracks the minimum bytes to completion; tokens that cannot finish within the remaining budget are masked; property tests with random logits and random schemas |
| LoRA on a model whose embeddings never saw JSON tokens may underperform | Report full fine-tuning and LoRA side by side; document the gap as a failure case if it appears |
| Harness not ready when this build reaches the last milestone | Guarded imports, adapter logic unit-tested without the harness, integration tests marked `integration` |
| Network unavailable for TinyStories | Bundled corpus and synthetic data keep all tests and the demo offline; only `make results` needs the slice once |
