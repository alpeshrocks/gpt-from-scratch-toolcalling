#!/usr/bin/env bash
# Drive the scratch model with the sibling coding agent (Project 2), for real.
#
# Starts `scratchgpt serve` on a free local port, then (1) sends one request through
# the sibling's own OpenAI-compatible provider with its real tool schemas, and
# (2) runs the sibling's full agent loop on a one-line task in a throwaway workspace.
# The transcript is written to results/sibling/codeagent_run.txt.
#
# Needs the sibling repository with its virtual environment (`uv sync` there) and a
# fine-tuned checkpoint here (`make results`).
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
sibling="${CODEAGENT_DIR:-$here/../coding-agent-from-scratch}"
python="$sibling/.venv/bin/python"
codeagent="$sibling/.venv/bin/codeagent"
if [[ ! -x "$python" || ! -x "$codeagent" ]]; then
  echo "sibling coding agent not found at $sibling (run uv sync there)" >&2
  exit 1
fi

cd "$here"
port="$(uv run python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
workspace="$(mktemp -d)"
uv run scratchgpt serve --port "$port" >"$workspace/server.log" 2>&1 &
server=$!
cleanup() { kill "$server" 2>/dev/null || true; rm -rf "$workspace"; }
trap cleanup EXIT

for _ in $(seq 1 120); do
  if curl -fs "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; then break; fi
  sleep 1
done
curl -fs "http://127.0.0.1:$port/healthz" >/dev/null

mkdir -p "$workspace/repo/src" "$workspace/sessions" results/sibling
printf 'def greet(name):\n    return f"hello {name}"\n' >"$workspace/repo/src/main.py"
out="results/sibling/codeagent_run.txt"
{
  echo "== 1. One request through the sibling provider (its six real tool schemas) =="
  "$python" "$here/scripts/codeagent_probe.py" "http://127.0.0.1:$port/v1"
  echo
  echo "== 2. The sibling agent loop on a one-line task =="
  "$codeagent" run --workspace "$workspace/repo" --provider openai --model scratchgpt \
    --base-url "http://127.0.0.1:$port/v1" --mode read-only --sandbox local --no-verify \
    --no-compaction --max-steps 4 --session-dir "$workspace/sessions" --plain \
    "Read src/main.py for me." 2>&1 | sed -E 's/session [0-9]{8}-[0-9]{6}-[0-9a-f]+/session <id>/'
} | tee "$out"
