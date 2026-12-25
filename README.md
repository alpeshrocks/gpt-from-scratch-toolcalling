# scratchgpt

<!-- badges -->
[![ci](https://github.com/alpeshrocks/pytorch-gpt-tool-calling/actions/workflows/ci.yml/badge.svg)](https://github.com/alpeshrocks/pytorch-gpt-tool-calling/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![types](https://img.shields.io/badge/mypy-strict-blue)
![lint](https://img.shields.io/badge/lint-ruff-blue)
![licence](https://img.shields.io/badge/licence-MIT-green)

A GPT written from scratch in plain PyTorch (tokenizer, model, training loop, key-value cache, LoRA, quantisation), fine-tuned to emit strict JSON tool calls, with a hand-written schema-constrained decoder and an OpenAI-compatible server.

Everything in the "Measured results" section was produced on one laptop by commands in this repository; `make results` regenerates it from fixed seeds. Larger experiments that were not run are listed separately under "Projected results (not yet measured)".

## Measured results

Hardware for every number below: Apple M3 (8 cores, 16 GB), shared with seven other builds while these ran, PyTorch capped at 4 threads, training on the `mps` device, evaluation and timing on the CPU. Cost: zero dollars; everything ran locally and no paid API was called. The full report with the loss curve is [results/RESULTS.md](results/RESULTS.md); the raw artefacts are in [results/](results/).

### Pre-training

3,443,136-parameter model (6 layers, 6 heads, width 192, context 256, BPE vocabulary 4,096), 2,500 steps of batch 16 on an 8 MB TinyStories slice (2,044,771 tokens), seed 0, `mps`.

| Quantity | Value |
| --- | --- |
| Tokens processed | 10,240,000 (5.0 passes over the slice) |
| Wall time | 14.9 min |
| Final train loss (mean of last 50 steps) | 2.128 |
| Final validation loss | 2.176 |
| Validation perplexity | 8.8 |
| Loss of a uniform guess, ln(vocab) | 8.318 |

![Loss curve](results/pretrain/loss_curve.png)

Three samples (temperature 0.8, top-k 50, 80 new tokens, seeds 0 to 2; prompt in bold, text unedited, including its mistakes):

- **Once upon a time**, there was a little boy named Timmy. Timmy loved to play with his toys and run around with his friends. One day, Timmy and his friends went to the park to play. They played with the dolls and the swings. But then Timmy's friend, a little boy named Tim, wanted to play. Tim and his friend Sarah went to a play with a train. They had so
- **The little dog** did not listen. He tried to talk to the little dog and say "Come back. He is not a good dog!" The dog wagged its tail. The dog wagged its tail and barkled. "Hey, stop! You are bad!" the dog shouts. "You are a mean dog!" The dog does not listen. He slsts bark. He runs to the
- **One day, a girl named Lily** found her toy car. She was very happy and picked it up. Lily wanted to play with it, but her toy car was too big and heavy for her car. Lily's mom came into her room and saw her crying. She said, "Lily, you don't want to play with your car," she said. Lily was sad and said, "Don't worry,

### Ablations

Validation loss after 300 steps of batch 32 at context 128, two seeds, the same data order for every variant, `mps`. The largest gap between the two seeds of one variant, 0.033, is the noise level against which the deltas should be read.

| Variant | Parameters | Seed 0 | Seed 1 | Mean | Delta |
| --- | --- | --- | --- | --- | --- |
| rotary + RMSNorm (baseline) | 1.31M | 3.490 | 3.471 | 3.481 | +0.000 |
| learned positions + RMSNorm | 1.33M | 3.783 | 3.750 | 3.766 | +0.286 |
| rotary + LayerNorm | 1.31M | 3.479 | 3.454 | 3.467 | -0.014 |
| smaller model, rotary + RMSNorm | 0.36M | 3.950 | 3.959 | 3.955 | +0.474 |

Reading:

- Rotary positions beat learned positions by about nine times the noise level at this step count.
- LayerNorm versus RMSNorm is inside the noise. This run cannot tell them apart.
- The quarter-size model (width 64, 2 layers) is clearly worse.
- These are short runs. They say which variant learns faster in 300 steps, not which is better at convergence.

### Key-value cache

Greedy decoding of the 3,443,136-parameter model from a 9-token prompt, CPU, 4 threads, median of 5 alternating runs after one warm-up. One-minute load average during the run: 38.4.

| New tokens | Uncached tok/s | Cached tok/s | Speed-up | Identical output |
| --- | --- | --- | --- | --- |
| 32 | 117 | 214 | 1.8x | yes |
| 64 | 106 | 191 | 1.8x | yes |
| 128 | 77 | 256 | 3.3x | yes |
| 224 | 51 | 223 | 4.4x | yes |

The speed-up grows with length because the uncached path recomputes the whole prefix for every token. The absolute rates are noisy on a loaded machine; the "identical output" column is the part that is exact, and a unit test asserts it.

### Tool calling

200 held-out synthetic requests over a universe of 12 tools, of which 3 to 5 are offered per request. No request string is shared with the 8,000 training examples. Greedy decoding, at most 96 new tokens. Fine-tuning: 600 steps of batch 32, seed 0. LoRA: rank 16 on 24 matrices, 294,912 trainable parameters (8.6 percent of the model).

- Valid JSON: the output parses and validates against the schema of the offered tools.
- Correct tool: the tool name matches.
- Correct arguments: name and every argument match exactly.

| Model | Step | Decoding | Valid JSON | Correct tool | Correct arguments |
| --- | --- | --- | --- | --- | --- |
| pre-trained, no fine-tuning | 0 | unconstrained | 0.0% | 0.0% | 0.0% |
| pre-trained, no fine-tuning | 0 | constrained | 100.0% | 27.5% | 0.5% |
| full fine-tune | 50 | unconstrained | 0.0% | 0.0% | 0.0% |
| full fine-tune | 50 | constrained | 100.0% | 69.5% | 0.5% |
| full fine-tune | 150 | unconstrained | 91.0% | 91.0% | 12.5% |
| full fine-tune | 150 | constrained | 100.0% | 99.5% | 15.5% |
| full fine-tune | 300 | unconstrained | 99.5% | 99.5% | 89.5% |
| full fine-tune | 300 | constrained | 100.0% | 100.0% | 90.0% |
| full fine-tune | 600 | unconstrained | 100.0% | 100.0% | 99.5% |
| full fine-tune | 600 | constrained | 100.0% | 100.0% | 99.5% |
| LoRA fine-tune | 600 | unconstrained | 65.5% | 65.5% | 9.5% |
| LoRA fine-tune | 600 | constrained | 100.0% | 100.0% | 16.0% |
| synthetic data only, no pre-training | 600 | unconstrained | 100.0% | 100.0% | 96.5% |
| synthetic data only, no pre-training | 600 | constrained | 100.0% | 100.0% | 96.5% |

Reading:

- Constrained decoding makes every output valid, at every stage, by construction. It does not make the output correct: on the model that was never fine-tuned it yields valid calls with the right tool 27.5 percent of the time and the right arguments 0.5 percent of the time.
- Constrained decoding helps most on a half-trained model (step 50: correct tool from 0.0 to 69.5 percent; LoRA: valid JSON from 65.5 to 100.0 percent). On the fully fine-tuned model it changes nothing measurable, because that model already emits valid JSON.
- The model sees only tool names in its prompt. The decoder, not the model, enforces the schemas. The numbers measure format learning and argument copying on a closed tool universe, not generalisation to unseen tools.
- The control row is the honest caveat about pre-training: a model trained on the synthetic data alone reaches 96.5 percent, so story pre-training adds 3 points here, which is 6 requests out of 200 on one seed.

### Quantisation

Pre-trained model, validation loss on 40 fixed batches of 16 x 256 tokens, CPU. Speed is greedy decoding with the cache, 128 new tokens, median of 5 interleaved rounds; one-minute load average during the run: 74.8.

| Weights | Size | Compression | Validation loss | Delta | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| float32 (reference) | 13.77 MB | 1.00x | 2.1756 | +0.0000 | 209 |
| 8-bit, per-row min-max | 3.57 MB | 3.86x | 2.1757 | +0.0001 | 187 |
| 4-bit, per-row min-max | 1.85 MB | 7.46x | 2.2042 | +0.0286 | 221 |
| 4-bit, per-row clip search | 1.85 MB | 7.46x | 2.1973 | +0.0217 | 211 |

Quantisation here buys size, not speed: the weights are expanded to float32 at load time and every row runs the same kernels, so the differences in the last column are measurement noise. The float32 size counts the tied embedding matrix twice, as the checkpoint file does.

### Harness run

The 25-task suite in [evals/suites/toolcall](evals/suites/toolcall) run through the portfolio evaluation harness with `evals run` (one model call per task, success is an exact match on tool name and arguments, 95 percent Wilson interval). `full` is the fully fine-tuned model, `lora` the merged LoRA fine-tune. Summaries are stored in [results/harness](results/harness).

| Run | Tasks | Trials | Valid JSON | Correct tool | Success rate | Latency p50 |
| --- | --- | --- | --- | --- | --- | --- |
| full-constrained | 25 | 1 | 100.0% | 100.0% | 100.0% (86.7% to 100.0%) | 115 ms |
| full-unconstrained | 25 | 1 | 100.0% | 100.0% | 100.0% (86.7% to 100.0%) | 69 ms |
| lora-constrained | 25 | 1 | 100.0% | 100.0% | 28.0% (14.3% to 47.6%) | 89 ms |
| lora-unconstrained | 25 | 1 | 72.0% | 72.0% | 24.0% (11.5% to 43.4%) | 65 ms |

The suite is saturated by the fully fine-tuned model, so with 25 tasks the interval still reaches down to 86.7 percent. It is a smoke test of the integration and a check of the decoder on the weaker model, not a hard benchmark.

## Demo

`make demo` writes [docs/demo.txt](docs/demo.txt). Below is an excerpt of the transcript of a real run with the fine-tuned model (two of the four agent turns are omitted): free versus constrained decoding, then a small agent loop over the HTTP endpoint (request, tool call, tool result, answer).

```text
Using the fine-tuned model from `make results`: runs/toolcall/full.pt
Model: 3,443,136 parameters, vocabulary 4,096.

== 1. Free versus schema-constrained decoding (greedy) ==

request       Set a timer for 25 minutes.
unconstrained {"name":"set_timer","arguments":{"minutes":25}}   [schema-valid: True]
constrained   {"name":"set_timer","arguments":{"minutes":25}}   [schema-valid: True by construction]

request       Turn off the light in the kitchen.
unconstrained {"name":"toggle_light","arguments":{"room":"kitchen","on":false}}   [schema-valid: True]
constrained   {"name":"toggle_light","arguments":{"room":"kitchen","on":false}}   [schema-valid: True by construction]

== 2. Agent loop over the OpenAI-compatible endpoint ==
Server listening at http://127.0.0.1:54345/v1
GET /v1/models -> ['scratchgpt']

USER       Set a timer for 25 minutes.
MODEL      tool_call set_timer({"minutes": 25})
TOOL       {"status":"ok"}
MODEL      The set_timer call succeeded.

USER       Read docs/plan.md for me.
MODEL      tool_call read_file({"path": "docs/plan.md"})
TOOL       {"status":"error","reason":"not found"}
MODEL      The read_file call failed: not found.
```

Without a checkpoint from `make results`, the demo trains a small model on the bundled corpus first, so it also runs offline on a fresh clone.

## Architecture

```mermaid
flowchart TD
    subgraph Data
        TS[TinyStories slice<br/>pinned revision, cached outside git]
        BC[Bundled corpus]
        SY[Synthetic tool-call generator<br/>12 tools, seeded]
        GL[Public function-calling loader]
    end
    TOK[BPE tokenizer<br/>bytes + special tokens]
    subgraph Model
        GPT[GPT: embeddings, rotary positions,<br/>pre-norm blocks, tied head]
        KV[Key-value cache]
        LORA[LoRA adapters<br/>merge / unmerge]
        Q[8-bit / 4-bit quantisation]
    end
    TR[Trainer: AdamW groups, warm-up + cosine,<br/>clipping, accumulation, AMP, exact resume]
    subgraph Decoding
        SMP[Sampling: temperature, top-k, top-p]
        SCH[JSON Schema subset] --> AUT[Byte automaton<br/>derivative nodes]
        AUT --> LIFT[Token masks over the BPE vocabulary]
    end
    CALLER[ToolCaller]
    SRV[FastAPI server<br/>POST /v1/chat/completions]
    EV[Harness adapter<br/>evals run]
    EXT[lora-external script<br/>open-weight model, projected]

    TS --> TOK
    BC --> TOK
    SY --> TOK
    TOK --> TR --> GPT
    GPT --- KV
    LORA --> GPT
    GPT --> Q
    GPT --> SMP
    SMP --> CALLER
    LIFT --> CALLER
    CALLER --> SRV
    CALLER --> EV
    GL --> EXT
    LORA --> EXT
```

| Path | Contents |
| --- | --- |
| `src/scratchgpt/tokenizer.py` | Byte-level BPE: training, encoding, special tokens, save and load |
| `src/scratchgpt/model/` | RMSNorm, rotary embeddings, attention with cache, GPT |
| `src/scratchgpt/train/` | Optimiser groups, schedule, trainer, checkpoints, metrics, loss curve |
| `src/scratchgpt/generate.py` | Sampling, cached decoding, cache benchmark |
| `src/scratchgpt/constrain/` | Schema compiler, byte automaton, token lifting, constrained sampling |
| `src/scratchgpt/toolcall/` | Wire format, prompt layout, synthetic data, public-dataset loader, metrics |
| `src/scratchgpt/lora.py`, `lora_external.py` | LoRA layers; fine-tuning script for an open-weight model |
| `src/scratchgpt/quantize.py` | Per-row affine quantisation, 4-bit packing |
| `src/scratchgpt/serve/` | OpenAI-compatible Chat Completions server |
| `src/scratchgpt/experiments/`, `report.py` | The measured runs and the report generator |
| `src/scratchgpt/evals_adapter.py`, `suite.py` | Harness agent, custom check, suite generator |

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). No API key is needed.

```bash
make setup      # uv sync with the data, tensorboard and transformers extras
make check      # ruff, ruff format --check, mypy --strict, pytest
make demo       # offline end-to-end demo; writes docs/demo.txt
make results    # fetch the TinyStories slice once, then regenerate every measured number
make harness    # run the 25-task suite through the sibling evaluation harness
```

`make results` needs the network once (about 8 MB streamed from the Hugging Face Hub at a pinned revision) and roughly 35 to 40 minutes on the laptop described above under the same shared load. `make harness` needs the sibling repository `../agent-eval-harness` checked out next to this one; nothing else does.

Individual commands:

```bash
uv run scratchgpt tokenizer train --corpus bundled --vocab-size 512 --out runs/tiny/tokenizer.json
uv run scratchgpt train --corpus bundled --tokenizer runs/tiny/tokenizer.json --out runs/tiny \
    --steps 200 --d-model 64 --n-layer 2 --n-head 2 --block-size 64
uv run scratchgpt sample "Once upon a time" --checkpoint runs/tiny/model.pt --tokenizer runs/tiny/tokenizer.json
uv run scratchgpt serve --port 8000      # after `make results`
```

A request against the server:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "scratchgpt",
  "messages": [{"role": "user", "content": "Set a timer for 25 minutes."}],
  "tools": [{"type": "function", "function": {"name": "set_timer",
    "parameters": {"type": "object", "properties": {"minutes": {"type": "integer", "minimum": 1, "maximum": 180}},
                   "required": ["minutes"]}}}]
}'
```

Docker: the `Dockerfile` builds a CPU-only image whose default command is the demo. The image was not built in this environment because no Docker daemon was available.

## Design decisions

The reasoning, with alternatives, is in [DESIGN.md](DESIGN.md). In short:

- **No model library.** Attention is written out as scores, mask, softmax and weighted sum. `transformers`, `nn.Transformer` and `nn.MultiheadAttention` are not used by the scratch model. `transformers` is an optional extra used only to load an open-weight model for the projected LoRA run.
- **Byte-level BPE with digits as single chunks.** Numbers are always spelled digit by digit, which makes copying an integer into a call a uniform task.
- **Special tokens are never parsed from user text.** `encode()` treats `<|call|>` in a request as ordinary characters, so a request cannot inject a control token.
- **Constrained decoding over bytes, by derivatives.** The schema compiles to immutable nodes whose derivative by a byte is the node for the remaining suffixes. The reachable nodes form a deterministic automaton that is built lazily and lifted to the BPE vocabulary through a byte trie. Tokens may end in the middle of a UTF-8 character; the automaton tracks the pending continuation bytes.
- **Termination is guaranteed.** Every state knows its shortest completion in bytes, and a token is allowed only if the call can still finish inside the token budget. Property tests drive the decoder with random logits, random schemas and the tightest budget, and check each sample with the independent `jsonschema` package.
- **Exact resumption.** A checkpoint carries the optimiser, the batch sampler's generator and the global generator. A test compares an interrupted and an uninterrupted run with `torch.equal`.
- **One LoRA implementation for both models.** The same wrapper adapts this model and a `transformers` model; the tied output head is never adapted.

## Projected results (not yet measured)

None of the following was run. The commands exist and are tested on small stand-ins; the estimates are reasoned from measured throughput and stated assumptions. No score is claimed.

### 1. Pre-training at 10 to 50 million parameters

```bash
uv run scratchgpt data fetch --data-dir data/large --train-bytes 400000000 --val-bytes 4000000
uv run scratchgpt tokenizer train --data-dir data/large --vocab-size 8192 --out runs/large/tokenizer.json
uv run scratchgpt train --data-dir data/large --tokenizer runs/large/tokenizer.json --out runs/large \
    --d-model 384 --n-layer 8 --n-head 8 --block-size 512 --batch-size 32 --grad-accum 2 \
    --steps 6000 --learning-rate 1e-3 --warmup-steps 300 --eval-interval 500 \
    --checkpoint-interval 500 --device cuda --amp
```

- Size: 8 x (12 x 384^2 + 768) + 384 = 14,162,304 parameters in the blocks plus 8,192 x 384 = 3,145,728 in the tied embedding, 17,308,032 in total.
- Budget: 6,000 x 64 x 512 = 196,608,000 tokens, roughly two passes over 400 MB of text at the measured 4 bytes per token.
- Estimate for this laptop: the measured run processed 10,240,000 tokens in 891.5 s, about 11,500 tokens per second, for 2,656,704 block parameters. Assuming cost per token scales with block parameters (a factor of 5.3), throughput would be about 2,150 tokens per second and the run would take about 25 hours with `--device mps`, under the same machine load. Attention cost at the longer context and memory pressure are not included, so this is a lower bound on the time.
- On a single rented GPU with `--amp` the run should be several times faster. That figure was not measured and no rental cost is quoted.
- Known obstacle: tokenising 400 MB with the pure-Python tokenizer is a long step in itself and was not timed.

### 2. LoRA fine-tune of an open-weight model

```bash
uv sync --extra hf --extra data
uv run scratchgpt lora-external --model Qwen/Qwen2.5-1.5B-Instruct --dataset glaive \
    --limit 20000 --steps 2000 --batch-size 4 --grad-accum 4 --rank 16 --alpha 32 \
    --max-tokens 1024 --device cuda --amp --out runs/lora_external
```

- The script loads the model, scores held-out examples, wraps the attention projections with this repository's LoRA layers, trains, scores again, and writes the adapter and `results/external/metrics.json`.
- It is unit-tested on a random stand-in model and on a randomly initialised `transformers` model. It was not run on real weights.
- Estimate: at most 2,000 x 16 x 1,024 = 32.8 million tokens through a 1.54 billion parameter model. At about 6 floating-point operations per parameter per token for a forward and backward pass, that is about 3 x 10^17 operations. On a 24 GB GPU sustaining an assumed 20 x 10^12 operations per second in mixed precision, about 4 hours; less if sequences are shorter than the cap.
- On the 16 GB laptop the float32 weights alone take about 6.2 GB, so the run was not attempted next to seven other builds.

### 3. End-to-end comparison with a frontier API model

The comparison uses the sibling coding agent (Project 2) as the agent loop and the harness as the judge, with the scratch model and a frontier model as interchangeable providers.

```bash
# terminal 1, this repository
uv run scratchgpt serve --port 8000

# terminal 2, in ../coding-agent-from-scratch
uv run evals run --suite evals/suites/bugfix --agent codeagent.evals_adapter:make_agent \
    --agent-arg provider=openai --agent-arg model=scratchgpt \
    --agent-arg base_url=http://127.0.0.1:8000/v1 --run-id scratchgpt --out runs/compare
uv run evals run --suite evals/suites/bugfix --agent codeagent.evals_adapter:make_agent \
    --agent-arg provider=anthropic --run-id frontier --out runs/compare   # needs ANTHROPIC_API_KEY
uv run evals compare runs/compare/scratchgpt runs/compare/frontier
```

- Compute: the scratch side is local and free. The frontier side is 12 tasks with a suite budget of 200,000 tokens per task, so at most 2.4 million tokens per trial. No price is quoted here; please refer pricing questions to the provider's sales team or current price list.
- Expectation, not a result: the measured one-line run below shows that the scratch model cannot sustain a multi-step loop outside its training distribution, so it is expected to solve none of the bug-fix tasks. The interesting output of this comparison is the size of the gap per dollar and per second, not who wins.

## Failure cases

Real failures from this build, kept because they are more informative than the successes.

- **The scratch model cannot drive a real coding agent.** `make sibling` starts the server and points the sibling coding agent at it; the transcript is [results/sibling/codeagent_run.txt](results/sibling/codeagent_run.txt). The server accepts the agent's six real tool schemas and the first reply is a valid call. In the full loop the model chose `list_dir()` for "Read src/main.py for me." and, after the tool result, produced fragments of repeated calls instead of an answer. The wire protocol is compatible; the model is not capable. A directory listing and a long system prompt are far outside what it was trained on.
- **LoRA underperformed full fine-tuning by a wide margin** (16.0 versus 99.5 percent correct arguments). The likely cause, not verified by a further experiment: the adapters leave the embedding matrix frozen, and the control tokens and JSON fragments were never seen during story pre-training, so their embeddings are still at initialisation. The stored failures show the pattern: tool names are right, argument values are copied from frequent training values instead of the request.
- **Valid is not correct.** The one remaining error of the fully fine-tuned model in 200 requests is `"amount":1066` for "Change 106 cad into eur." It is schema-valid in both decoding modes. Up to five failures per stage and decoding mode (62 in total) are logged in [results/toolcall/failures.jsonl](results/toolcall/failures.jsonl).
- **A cache bug caught by a test.** The causal mask for new tokens was first indexed by the rotary position offset instead of the number of cached keys. Outputs matched while both were equal and diverged otherwise; a shift-invariance test exposed it.
- **Strings with control characters could not be generated.** A property test found that the first string automaton had no path for characters below U+0020. The fix added `\u00XX` escapes as explicit states.
- **A benchmark that measured warm-up.** The first version of the timing code ran each variant in sequence without a warm-up. Under load it reported the cache as slower at 32 tokens and showed large speed differences between quantised variants that run identical kernels. Both benchmarks now warm up once and alternate the variants inside each round.
- **An ignore rule hid a package.** `.gitignore` listed `data/` without a leading slash, which also matched `src/scratchgpt/data/`. Git would not have tracked the package and ruff silently skipped it. A final look at what git would track caught it; the rule is now `/data/`.
- **The compute plan was wrong.** Pre-training was planned at about 6 minutes and took 14.9 on the shared machine. The ablations were cut to 300 steps and the second model size was made smaller instead of larger. Total training time across the measured runs was about 27 minutes against a budget of 25.

## Limitations

- The tool universe is closed (12 tools) and the test requests come from the same templates as the training requests, with different values. The tool-calling numbers do not measure generalisation to unseen tools or free phrasing.
- The model sees tool names, not schemas. A model of this size cannot read a JSON schema in context.
- The caller is single-step. The answer turn after a tool result is a learned template and breaks on foreign tool results.
- The schema subset is small: no `$ref`, no `pattern`, no `oneOf`, no numeric bounds on `number`. Unsupported keywords raise an error instead of being ignored. Objects are emitted with keys in declaration order and without whitespace.
- Quantisation reduces file size only; there are no integer kernels.
- `mps` is not bit-deterministic, so `make results` reproduces the loss numbers approximately, not bit for bit. The exact-reproducibility tests run on the CPU.
- Most numbers come from one seed. The ablation uses two, which bounds the noise but does not estimate it well.
- Timing numbers were taken on a machine under heavy shared load and should be read as ratios.
- The pure-Python tokenizer is slow on large corpora.

## Roadmap

1. Run the three projected experiments on a GPU.
2. Train the embeddings of new tokens alongside the LoRA adapters and repeat the comparison.
3. Put tool schemas in the prompt and test on held-out tools, with a larger model and context.
4. Batched constrained decoding, and a token-level bound in place of the byte-level one.
5. `$ref` and recursive schemas (needs a pushdown automaton).
6. Integer kernels or an export format so that quantisation buys speed.
7. More seeds for every table.

## Attribution and licences

Written for this repository, without copying code: the tokenizer, the model, the key-value cache, the training loop, the sampling code, the constrained decoder, LoRA, quantisation, the synthetic data generator, the server and the harness adapter.

Ideas and conventions taken from prior work:

| Source | What follows it here | Licence or reference |
| --- | --- | --- |
| nanoGPT and minGPT (Andrej Karpathy) | Overall shape of a small GPT: pre-norm block layout, weight tying, scaled initialisation of residual projections, decay and no-decay parameter groups, warm-up plus cosine schedule. No file was copied. | MIT |
| GPT-2 (Radford et al., 2019) | Byte-level BPE, initialisation scale | Paper |
| RoFormer (Su et al., 2021) | Rotary position embeddings | Paper |
| RMSNorm (Zhang and Sennrich, 2019) | Normalisation layer | Paper |
| LoRA (Hu et al., 2021) | Low-rank adapters, merge and unmerge | Paper |
| Brzozowski (1964); Outlines; llama.cpp grammars | Derivatives of regular languages; the idea of masking tokens with an automaton | Papers and projects; no code used |
| OpenAI Chat Completions | Wire format of the server | Public API reference |

Data and models:

| Asset | Use | Licence |
| --- | --- | --- |
| TinyStories (`roneneldan/TinyStories`, revision `f54c09fd`), Eldan and Li, 2023 | Pre-training slice, streamed and cached outside git; not redistributed | CDLA-Sharing-1.0 |
| `glaiveai/glaive-function-calling-v2` (revision `e7f4b645`) | Loader for the projected open-weight fine-tune; format and licence checked, not downloaded; tests use a synthetic fixture | Apache-2.0 |
| `Qwen/Qwen2.5-1.5B-Instruct` | Default model of the projected LoRA run; not downloaded | Apache-2.0 |
| Bundled corpus and synthetic tool-call data | Tests, demo, fine-tuning | Written for this repository, MIT |

This repository is released under the [MIT licence](LICENSE).

## Part of a portfolio

This is one of eight repositories that form a single system, with the evaluation harness as
the spine. Each stands alone; cloned side by side, they connect.

| # | Repository | Role |
| --- | --- | --- |
| 1 | [agent-eval-harness](https://github.com/alpeshrocks/agent-eval-harness) | The spine: runs any agent on task suites and scores it with confidence intervals |
| 2 | [coding-agent-from-scratch](https://github.com/alpeshrocks/coding-agent-from-scratch) | Framework-free coding agent: loop, tools, sandbox, compaction |
| 3 | [fpga-toolchain-mcp](https://github.com/alpeshrocks/fpga-toolchain-mcp) | MCP server for lint, simulation, synthesis and place-and-route |
| 4 | [durable-agent-orchestrator](https://github.com/alpeshrocks/durable-agent-orchestrator) | Crash-safe multi-agent workflows with human gates |
| 5 | **pytorch-gpt-tool-calling** (this repository) | Transformer from scratch plus a tool-calling fine-tune |
| 6 | [agentic-rag-ablation-benchmark](https://github.com/alpeshrocks/agentic-rag-ablation-benchmark) | Agentic retrieval with a stage-by-stage ablation |
| 7 | [agent-memory-system](https://github.com/alpeshrocks/agent-memory-system) | Long-term memory with write, recall and forget policies |
| 8 | [prompt-injection-redteam-guardrails](https://github.com/alpeshrocks/prompt-injection-redteam-guardrails) | Prompt-injection evaluation suite and defence matrix |

Overview, master plan and shared engineering standards: [agentic-ai-portfolio-overview](https://github.com/alpeshrocks/agentic-ai-portfolio-overview).

This repository works on its own: `make setup && make check` needs no sibling. The
connection to the rest of the system is an optional extra that resolves sibling folders,
so clone them into the same parent directory:

```bash
git clone https://github.com/alpeshrocks/agent-eval-harness ../agent-eval-harness
uv sync --extra evals
```

The `integration` workflow does the same on GitHub: it checks the siblings out side by
side and runs the tests that go through the real harness. The interface between the
repositories is frozen in the harness's [CONTRACT.md](https://github.com/alpeshrocks/agent-eval-harness/blob/main/docs/CONTRACT.md).

## Integration branch: modern quantization and KV hooks

This branch adds two standalone extension points with no sibling path dependencies:

- `src/scratchgpt/kv_hooks.py` defines the `KVCompressHook` protocol and two reference
  implementations (`SlidingWindowHook` and `UniformQuantKVHook`), wired optionally into
  `CausalSelfAttention.forward`, `Block.forward`, and `GPT.forward` via `kv_hook=None`.
  This matches the hook interface used by `llm-kv-cache-compression`.
- `src/scratchgpt/quant_bridge.py` loads `quant-export/v1` weight exports (`manifest.json`
  and `weights.npz`) produced by `llm-quantization-lab`, applies matching 2D linear weights
  to a `GPT` model, and compares exported reconstruction MSE against `scratchgpt.quantize`.
