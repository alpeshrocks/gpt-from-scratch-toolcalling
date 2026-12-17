.PHONY: setup lint typecheck test check data results harness sibling demo report serve clean

export OMP_NUM_THREADS ?= 4
DEVICE ?= auto
HARNESS_OUT := runs/harness

setup:
	uv sync --extra data --extra tb --extra hf

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

# Streams about 8 MB of TinyStories at a pinned revision (needs the network once).
data:
	uv run scratchgpt data fetch

# Regenerates every measured number in the README from fixed seeds.
results: data
	uv run scratchgpt experiment pretrain --device $(DEVICE)
	uv run scratchgpt experiment ablations --device $(DEVICE)
	uv run scratchgpt experiment kv-cache
	uv run scratchgpt experiment toolcall --device $(DEVICE)
	uv run scratchgpt experiment quantize
	uv run scratchgpt report

# Runs the 25-task suite through the sibling evaluation harness (after `make results`):
# the fully fine-tuned and the LoRA fine-tuned model, each with and without the decoder.
HARNESS_RUN = uv run evals run --suite evals/suites/toolcall \
	--agent scratchgpt.evals_adapter:make_agent --workers 1 --seed 0 --out $(HARNESS_OUT)

harness:
	uv sync --extra data --extra tb --extra hf --extra evals
	uv run evals validate --suite evals/suites/toolcall
	rm -rf $(HARNESS_OUT) results/harness
	$(HARNESS_RUN) --run-id full-constrained --agent-arg constrained=true
	$(HARNESS_RUN) --run-id full-unconstrained --agent-arg constrained=false
	$(HARNESS_RUN) --run-id lora-constrained --agent-arg constrained=true \
		--agent-arg checkpoint=runs/toolcall/lora_merged.pt --agent-arg name=scratchgpt-lora-constrained
	$(HARNESS_RUN) --run-id lora-unconstrained --agent-arg constrained=false \
		--agent-arg checkpoint=runs/toolcall/lora_merged.pt --agent-arg name=scratchgpt-lora-unconstrained
	for run in full-constrained full-unconstrained lora-constrained lora-unconstrained; do \
		mkdir -p results/harness/$$run; \
		cp $(HARNESS_OUT)/$$run/summary.json $(HARNESS_OUT)/$$run/run.json results/harness/$$run/; \
	done
	uv run scratchgpt report

# Drives the scratch model with the sibling coding agent (Project 2); needs its virtual environment.
sibling:
	./scripts/run_with_codeagent.sh

demo:
	uv run scratchgpt demo | tee docs/demo.txt

report:
	uv run scratchgpt report

serve:
	uv run scratchgpt serve

clean:
	rm -rf runs .pytest_cache .mypy_cache .ruff_cache .hypothesis
