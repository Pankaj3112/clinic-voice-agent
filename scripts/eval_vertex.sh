#!/usr/bin/env bash
# One eval pass on Vertex : restart the API with the given flags, run all scenarios.
# The clinic clock is pinned to next Monday 9 am (both the API and the harness), so results don't depend on the day.
# Usage: LABEL=v5 scripts/eval_vertex.sh        (RUNS=1, SCEN="-s refill -s records_fax_deadline" to narrow it)
set -u
cd "$(dirname "$0")/.."
export LLM_BACKEND=vertex GCP_PROJECT=your-gcp-project GCP_LOCATION=global
# The prompt as deployed (compose.vm.yaml sets VOICE_FILLERS=1): "don't announce lookups"
export VOICE_FILLERS=1
# Vertex only: an empty key turns off the OpenRouter fallback (agent, classifiers, caller), so every result is from one
# model and no OpenRouter credit is used. Live calls keep the fallback (a stalled turn there is dead air).
export OPENROUTER_API_KEY=
export FASTLLM_BUDGET_SCALE=3  # see config.py
export CLINIC_NOW=${CLINIC_NOW:-$(date -d "next monday" +%Y-%m-%dT09:00)}
for p in $(pgrep -f "uvicorn clinic_agent.api:app"); do [ "$(cat /proc/$p/comm)" != bash ] && kill "$p"; done
sleep 2
nohup uv run uvicorn clinic_agent.api:app --port 8791 > "logs/api-$LABEL.log" 2>&1 &
sleep 6
EVAL_LABEL=$LABEL uv run python evals/sim.py -n "${RUNS:-3}" --quiet ${SCEN:-} > "logs/eval-$LABEL.log" 2>&1
tail -2 "logs/eval-$LABEL.log"
