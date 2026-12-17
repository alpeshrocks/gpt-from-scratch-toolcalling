# Design notes

This document records the decisions that shaped the repository, the alternatives
that were considered, and what would change with more time. Measured numbers
live in the README and in `results/`; this file is about reasoning.

## 1. Tokenizer

**Decision.** Byte-level BPE with the 256 byte values as the base vocabulary,
trained with a word-frequency table, an inverted pair index and a lazy max-heap.

**Alternatives.**

- *Character-level vocabulary.* Simple, but sequences are four to five times
  longer, and a tool call would not fit the context of a small model.
- *A pre-built tokenizer (tiktoken, `tokenizers`).* Faster and battle-tested, but
  the specification asks for one written from scratch, and owning it made two
  later features straightforward: the constrained decoder walks the raw byte
  string of every token, and the prompt builder controls exactly when a special
  token may appear.
- *Naive BPE training* (recount all pairs after every merge). Quadratic in
  practice; the incremental version only revisits the words that contain the
  merged pair, which keeps training on a 2 MB sample practical in pure Python.

**Details that matter.**

- The chunk pattern partitions every string (property-tested), and digits are
  single-character chunks. Numbers are therefore always spelled digit by digit,
  which turns "copy this integer into the call" into a uniform task instead of
  one that depends on which digit pairs happened to merge.
- `encode()` does not recognise special-token strings unless asked. User text and
  tool results are untrusted; a request that contains the literal text `<|call|>`
  must not be able to inject a control token. There is a test for this.
- Ties between equally frequent pairs are broken by the numerically smaller
  pair, so training is deterministic.

## 2. Model

**Decision.** Pre-norm decoder blocks, RMSNorm, rotary position embeddings on
queries and keys, GELU MLP, no biases, tied input and output embeddings.
Attention is written out (scores, mask, softmax, weighted sum).

**Alternatives.**

- *`F.scaled_dot_product_attention`.* An informal probe on this machine (not a
  stored result) showed no advantage over the explicit version on MPS at these
  sizes, so the explicit version stays: it is the one the causal-masking test and
  the cache are easiest to reason about.
- *Learned absolute positions and LayerNorm.* Kept as configuration switches so
  that the ablation compares them at equal steps and seeds.
- *A preallocated cache buffer.* The cache concatenates keys and values per step.
  At a context of 256 the copying is negligible next to the forward pass; a ring
  buffer would matter for contexts in the thousands.

**Cache correctness.** Keys are cached after the rotary rotation, so a cached key
never needs its position again. The causal mask for new tokens is indexed by the
number of cached keys, not by the rotary offset; an early version conflated the
two and a shift-invariance test caught it (see "Failure cases" in the README).

## 3. Training loop

**Decision.** One `Trainer` that owns model, optimiser, gradient scaler and a
private batch-sampling generator, and that can serialise all of it.

- *Exact resumption.* The checkpoint holds the sampler generator state and the
  global PyTorch generator state (dropout). Evaluation uses its own generator,
  so the evaluation cadence cannot perturb training. The test trains 12 steps
  straight, and 5 steps plus checkpoint plus 7 steps in a freshly constructed
  trainer with a different initial seed, and compares weights and Adam moments
  with `torch.equal`, with and without dropout.
- *Weight decay groups.* Matrices are decayed, vectors (norm gains, biases) are
  not. A tied matrix appears once.
- *Mixed precision.* float16 autocast with a gradient scaler on CUDA, float16
  autocast on MPS, bfloat16 on the CPU. The measured runs use float32: an
  informal probe on this M3 (not a stored result) showed only a small gain from
  MPS autocast, not enough to justify a second source of numerical difference
  in the ablation.
- *Checkpoints are loaded with `weights_only=True`*, so a checkpoint file cannot
  execute code.

**Alternative considered: a learning-rate scheduler object.** A pure function
`lr_at(step, config)` is easier to test and makes resumption trivial, because the
rate depends only on the step counter.

## 4. Constrained decoding

This is the part of the repository with the most original design.

**Decision.** Compile the schema into *derivative nodes* over UTF-8 bytes. A node
denotes a set of byte strings; `derive(byte)` returns the node for the remaining
suffixes. Nodes are immutable and compare by value, so the nodes reachable from
a schema form a deterministic automaton that is materialised lazily and shared
by every schema compiled against the same tokenizer.

**Why bytes and not characters.** BPE tokens are byte strings and can end in the
middle of a multi-byte character. A character-level automaton would have to
forbid such tokens. The byte automaton tracks the pending continuation bytes of
a UTF-8 sequence, which also rules out overlong encodings and surrogates, while
string lengths are still counted in characters as JSON Schema requires.

**Why derivatives and not an explicit NFA.**

- Integer ranges are exact without building a digit trie: a prefix stays alive
  while some completion lies in `[minimum, maximum]`.
- `anyOf` is a set union and needs no backtracking.
- Two tool sets that share a tool reach the same state after the tool name, so
  token masks are reused across requests.

**Lifting to tokens.** The vocabulary is a byte trie that is walked together with
the automaton; a dead byte prunes every token below it. Masks are cached per
state.

**The termination guarantee.** Every node knows the length of its shortest
completion. A token is allowed only if the state it leads to can still finish
within the remaining token budget; since every byte is a token, a state that
needs `n` bytes needs at most `n` tokens. The stop token is allowed only in an
accepting state. Output is therefore valid by construction, not "valid unless
truncated". The property tests drive the decoder with random logits, random
schemas and the tightest possible budget, and check every sample with the
independent `jsonschema` package.

**What the language deliberately leaves out.** Keys in declaration order, no
whitespace, no exponents, closed objects. Each restriction keeps the automaton
small and every output remains valid against the schema as written. Unsupported
keywords raise an error instead of being ignored, because silently dropping a
`pattern` would break the guarantee.

**Alternatives.** Token-level grammars (llama.cpp GBNF), Outlines-style regex
compilation to a token FSM, or rejection sampling. The first two are what this
implements in miniature; rejection sampling offers no bound on retries and no
guarantee.

## 5. Tool-calling format and data

**Decision.** The scratch model sees tool *names* in its prompt and the decoder
enforces the *schemas*. A model of a few million parameters cannot read a JSON
schema in context; pretending otherwise would produce a table that measures the
decoder and calls it the model. The split of responsibilities is stated wherever
the numbers appear.

**Synthetic data.** Twelve tools, a few phrasings each, closed value pools, and a
held-out test set with no request string in common with training. It measures
format learning and argument copying on a closed universe. It does not measure
generalisation to unseen tools, and the README says so.

**Public data.** `glaiveai/glaive-function-calling-v2` (Apache-2.0) for the
open-weight fine-tune, because it is ungated and its format is simple enough to
parse robustly. Its calls wrap the arguments in single quotes, so the parser has
a tolerant path and counts what it skips instead of failing a whole run.

## 6. LoRA

**Decision.** A wrapper module around `nn.Linear` with `merge` and `unmerge`,
applied by regular expression over qualified module names, so the same code
adapts this repository's model and a `transformers` model.

- The tied output head is never adapted: merging into it would also change the
  input embedding.
- `strip_lora` merges and restores the original module tree, so a LoRA
  fine-tuned model saves and loads exactly like a fully fine-tuned one.

## 7. Quantisation

**Decision.** Per-row uniform affine quantisation with an optional clipping
search, storing `offset + scale * code`. 4-bit codes are packed two to a byte.

**What it is not.** There are no integer kernels, so inference still runs in
float32 after expanding the weights at load time. The table reports size and
validation loss, and reports decoding speed only to show that it does not change.
GPTQ-style error compensation and per-group scales are the obvious next steps
for 4 bits.

**Benchmark method.** The first version timed each variant in sequence without a
warm-up and, on a loaded machine, showed speed differences between variants that
run identical float32 kernels. Both timing benchmarks now do one untimed
generation first and alternate the variants inside every round, so drift in
machine load is shared. The one-minute load average is stored with the result.

## 8. Serving

**Decision.** FastAPI with Pydantic wire models for the Chat Completions subset
the sibling coding agent actually sends (verified against its
`openai_compat.py`): system and user messages, `tools`, `max_tokens`, assistant
`tool_calls` and `tool` results in the history, non-streaming. Streaming is
implemented as a short sequence of server-sent events carrying the finished
message, because the reply is at most a few dozen tokens.

A lock serialises generation: the constraint caches are not thread-safe and the
model saturates the thread pool anyway.

**What the server does after a tool result.** A request whose history ends in a
tool result gets a free-text answer turn, not another call: the caller is a
single-step tool caller by design. Driving it with a multi-step coding agent
therefore fails after the first call (see "Failure cases" in the README); that
is a capability limit of the model, not a protocol mismatch.

## 9. Results that changed the design or the claims

- **LoRA was far weaker than full fine-tuning.** The adapters leave the embedding
  matrix frozen, and the control tokens were never trained during story
  pre-training. That is the most likely cause; it has not been confirmed by an
  experiment. The fix to try first is training the rows of the new tokens
  alongside the adapters.
- **Pre-training added little to tool calling.** A model trained on the synthetic
  data alone comes close to the fine-tuned one. The synthetic task is learnable
  from scratch, so the table cannot support a strong claim about transfer.
- **The harness suite saturates.** The fully fine-tuned model solves all 25
  tasks with and without the decoder, so the harness target also runs the LoRA
  model, where the decoder changes the outcome.

## 10. What would change with more time

1. Run the projected experiments: the 10 to 50 million parameter pre-training
   run, the open-weight LoRA fine-tune and the frontier-model comparison.
2. Put tool schemas in the prompt and test on unseen tools, which needs a larger
   model and a larger context.
3. Batched constrained decoding (masks per row) and a token-level shortest-path
   bound instead of the byte-level one.
4. `$ref` and recursion in schemas, which needs a pushdown automaton.
5. Integer kernels or a GGUF export so that quantisation buys speed, not only size.
6. More seeds for the ablation; two seeds only bound the noise, they do not
   estimate it well.
