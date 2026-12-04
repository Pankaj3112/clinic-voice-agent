#!/usr/bin/env bash
# One eval pass on Vertex : restart the API with the given flags, run all scenarios.
# Usage: LABEL=v3-vertex GROUNDING_CHECK=1 scripts/eval_vertex.sh
set -u
cd "$(dirname "$0")/.."
export LLM_BACKEND=vertex GCP_PROJECT=your-gcp-project GCP_LOCATION=global
for p in $(pgrep -f "uvicorn clinic_agent.api:app"); do [ "$(cat /proc/$p/comm)" != bash ] && kill "$p"; done
sleep 2
nohup uv run uvicorn clinic_agent.api:app --port 8791 > "logs/api-$LABEL.log" 2>&1 &
sleep 6
EVAL_LABEL=$LABEL uv run python evals/sim.py -n "${RUNS:-3}" --quiet ${SCEN:-} > "logs/eval-$LABEL.log" 2>&1
tail -2 "logs/eval-$LABEL.log"
