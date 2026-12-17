# Specification: GPT from scratch with a tool-calling fine-tune

Package `scratchgpt`, command-line interface `scratchgpt`. Project 5 of the
portfolio (see [CONTRACT.md](https://github.com/alpeshrocks/agent-eval-harness/blob/main/docs/CONTRACT.md) for the integration
contract this repository codes against).

## 1. Purpose

A decoder-only transformer that is implemented, trained, sampled, quantised and
served by code in this repository, then fine-tuned to emit strict JSON tool calls
so that it can sit behind an OpenAI-compatible endpoint and be driven by an agent
loop. The first half shows the transformer at the level of code. The second half
connects model training to agent behaviour: a hand-written LoRA, a hand-written
schema-constrained decoder and a measured before-and-after tool-calling table.

## 2. Scope

In scope:

- Byte-pair-encoding tokenizer, model, training loop, sampling with a key-value
  cache, LoRA, weight quantisation and constrained decoding, all written here in
  plain PyTorch and plain Python.
- A seeded synthetic function-calling dataset and a loader for one public
  function-calling dataset.
- An OpenAI-compatible Chat Completions server with `tools` in and `tool_calls`
  out.
- Small-scale measured experiments on an Apple M3 (CPU or MPS) and an adapter
  that runs the model through the portfolio evaluation harness.

Out of scope in this build (implemented as code paths, not run):

- The 10 to 50 million parameter pre-training run.
- The LoRA fine-tune of a 1 to 3 billion parameter open-weight model.
- The end-to-end comparison against a frontier API model.

These three appear only under "Projected results (not yet measured)" in the
README, with exact commands and a compute estimate.

## 3. Functional requirements

| ID | Requirement |
| --- | --- |
| FR-1 | **Tokenizer.** Byte-level BPE trained from text: `train`, `encode`, `decode`, `save`, `load`, registered special tokens that are never split or produced by merges, exact round trip for any Unicode string including the empty string. |
| FR-2 | **Model.** Token embeddings, rotary position embeddings, pre-norm blocks with RMSNorm, multi-head causal self-attention, MLP, tied output weights. No `transformers`, `nn.Transformer` or `nn.MultiheadAttention`. Configuration switches: `pos = rotary or learned`, `norm = rmsnorm or layernorm`, and size (`n_layer`, `n_head`, `d_model`). |
| FR-3 | **Training loop.** AdamW with decay and no-decay parameter groups, linear warm-up plus cosine decay, gradient clipping, gradient accumulation, mixed precision where the device supports it, checkpointing, exact resumption, JSON Lines metrics, a matplotlib loss-curve artefact, optional TensorBoard behind an extra. |
| FR-4 | **Inference.** Temperature, top-k and top-p sampling; a key-value cache whose logits equal the uncached path; a benchmark of tokens per second with and without the cache. |
| FR-5 | **Data.** A pinned-revision TinyStories slice fetched by streaming through Hugging Face Datasets and cached outside git; a bundled self-written corpus so that tests never touch the network. |
| FR-6 | **LoRA.** Low-rank adapters with `merge` and `unmerge`, applied to the scratch model and to any module tree by name pattern; a script that applies them to an open-weight causal language model loaded through `transformers` (optional extra). |
| FR-7 | **Tool-call format.** A strict, compact JSON object `{"name": ..., "arguments": {...}}`; a seeded synthetic dataset generator (tool schemas, user requests, gold calls); a loader and parser for `glaiveai/glaive-function-calling-v2`. |
| FR-8 | **Constrained decoding.** A compiler from a stated JSON Schema subset to a byte-level automaton, lifted to the BPE vocabulary, that masks logits so every completed sample parses and validates. Unsupported keywords are rejected, never ignored. |
| FR-9 | **Serving.** `scratchgpt serve` exposes `POST /v1/chat/completions` (non-streaming and server-sent-event streaming), `GET /v1/models` and `GET /healthz`, with `tools` in and `tool_calls` out. |
| FR-10 | **Quantisation.** Post-training 8-bit and 4-bit weight quantisation with a validation-loss, size and speed comparison. |
| FR-11 | **Experiments.** `make results` regenerates the pre-training run, the ablations, the cache benchmark, the tool-calling tables and the quantisation table from fixed seeds into `results/`. |
| FR-12 | **Harness adapter.** An `agent_evals.Agent` that runs the scratch model as a single-step tool caller on `evals/suites/toolcall` (25 tasks, exact match on the call). |
| FR-13 | **Attribution.** The README states what follows nanoGPT and related references and what is original to this repository. |

## 4. Non-functional requirements

| ID | Requirement |
| --- | --- |
| NFR-1 | Typed Python 3.12; `mypy --strict` clean over `src/`; ruff lint and format clean. |
| NFR-2 | Tests need no network, no GPU and no sibling repository. Network, Docker and harness tests are marked and skip cleanly. |
| NFR-3 | Deterministic by default: every experiment takes a seed; CPU runs are bit-reproducible; resumption is exact. |
| NFR-4 | Total training compute for the measured results fits in roughly 25 minutes on an Apple M3 with at most 4 threads. |
| NFR-5 | Results integrity: every number in the README is produced by a command in this repository and stored under `results/`; projections sit in a separate section. |
| NFR-6 | No module above roughly 400 lines; logging through `logging`; no print statements outside the command-line entry points. |

## 5. Interfaces

### 5.1 Command line

```text
scratchgpt data fetch            Stream the pinned TinyStories slice into data/cache/
scratchgpt tokenizer train       Train the BPE tokenizer and save tokenizer.json
scratchgpt train                 Pre-train (or resume) from a JSON run configuration
scratchgpt sample                Sample text from a checkpoint
scratchgpt experiment pretrain   Measured pre-training run with curve and samples
scratchgpt experiment ablations  Position, norm and size ablations
scratchgpt experiment kv-cache   Cached versus uncached generation benchmark
scratchgpt experiment toolcall   Fine-tune and tool-calling evaluation tables
scratchgpt experiment quantize   8-bit and 4-bit quantisation table
scratchgpt toolcall generate     Write the seeded synthetic dataset as JSONL
scratchgpt toolcall suite        Write the 25-task harness suite under evals/suites/toolcall
scratchgpt lora-external         LoRA fine-tune of an open-weight model (extra: hf)
scratchgpt serve                 OpenAI-compatible server
scratchgpt demo                  Offline end-to-end demo (train, constrain, serve, call)
scratchgpt report                Render results/RESULTS.md from the stored artefacts
```

### 5.2 Tool-call wire format

The model emits exactly one compact JSON object and then the `<|end|>` token:

```json
{"name":"set_timer","arguments":{"minutes":15,"label":"pasta"}}
```

The prompt the scratch model sees is:

```text
<|tools|>name_a name_b name_c<|user|>request text<|call|>{...}<|end|>
```

optionally followed by `<|result|>tool output<|answer|>short reply<|end|>`.

### 5.3 JSON Schema subset accepted by the constrained decoder

- `type`: `object`, `array`, `string`, `integer`, `number`, `boolean`, `null`.
- `object`: `properties`, `required`; closed (only declared keys are emitted,
  so `additionalProperties` is accepted and has no further effect), keys in
  declaration order, optional keys may be omitted.
- `array`: `items`, `minItems`, `maxItems` (default maximum 8).
- `string`: `minLength`, `maxLength` (default maximum 64), `enum`, `const`. Any Unicode
  text; quotes, backslashes and control characters are emitted as JSON escapes
  (`\"`, `\\`, `\n`, `\u00XX`).
- `integer`: `minimum`, `maximum`, `enum`, `const` (default magnitude below 10^15).
- `number`: optional sign, integer part, optional fraction; no exponent, no bounds.
- `enum` and `const` of JSON scalars; `anyOf` of supported schemas.
- Annotation keywords (`description`, `title`, `default`, `examples`) are ignored.
- Any other keyword raises `UnsupportedSchemaError`.
- Output is compact JSON without insignificant whitespace.

### 5.4 HTTP

`POST /v1/chat/completions` accepts the OpenAI Chat Completions request fields
`model`, `messages`, `tools`, `tool_choice`, `temperature`, `top_p`,
`max_tokens`, `seed`, `stream`, and returns `choices[0].message.tool_calls`
with `finish_reason: "tool_calls"` when tools are offered, or text with
`finish_reason: "stop"` otherwise. Errors use the OpenAI error envelope.

### 5.5 Harness

`--agent "scratchgpt.evals_adapter:make_agent"` with
`--agent-arg checkpoint=PATH --agent-arg tokenizer=PATH --agent-arg constrained=true`;
custom check `scratchgpt.evals_adapter:check_tool_call`.

## 6. Data models

- `ModelConfig` (dataclass): `vocab_size`, `block_size`, `n_layer`, `n_head`,
  `d_model`, `mlp_ratio`, `dropout`, `pos`, `norm`, `tie_weights`.
- `TrainConfig` (dataclass): batch size, accumulation, steps, learning-rate
  schedule, weight decay, clipping, evaluation cadence, seed, device, AMP.
- `Checkpoint` (file): model, optimiser, gradient-scaler and random-generator
  state, step, both configurations.
- `ToolSpec` (Pydantic): `name`, `description`, `parameters` (JSON Schema).
- `ToolCall` (Pydantic): `name`, `arguments`.
- `Example` (Pydantic): `tools`, `request`, `call`, optional `result` and `answer`.
- OpenAI wire models (Pydantic): `ChatCompletionRequest`, `ChatCompletionResponse`.

## 7. Acceptance tests mapped to "Done when"

| "Done when" clause | Evidence |
| --- | --- |
| Training reproduces from one command with a fixed seed | `make results`; `tests/test_trainer.py::test_same_seed_same_weights` and `::test_exact_resumption` |
| All unit tests pass | `make check` (causal masking, shapes, cached versus uncached equality, single-batch overfit, plus the rest of the suite) |
| README shows the ablation table | `results/ablations/ablations.json`, rendered by `scratchgpt report` |
| README shows the before-and-after tool-calling table | `results/toolcall/metrics.json` |
| Recorded run of the model completing an agent task | `docs/demo.txt` (server plus HTTP client round trip) and `results/harness/` (25-task suite through `evals run`) |
