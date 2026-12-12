#!/usr/bin/env bash
# One eval pass on Vertex AI: restart the Clinic API, then run the simulated-caller scenarios.
# The clinic clock is pinned to next Monday 9 am (API and harness), so results don't depend on the day.
# Usage: LABEL=dev scripts/eval_vertex.sh          RUNS=1 SCEN="-s refill -s records_fax_deadline" to narrow it
# Needs GCP_PROJECT and application default credentials (gcloud auth application-default login).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
: "${LABEL:?set LABEL}" "${GCP_PROJECT:?set GCP_PROJECT}"
export LLM_BACKEND=vertex GCP_LOCATION=${GCP_LOCATION:-global}
export VOICE_FILLERS=1           # the deployed prompt
export OPENROUTER_API_KEY=       # one provider only: every result is from the same model
export FASTLLM_BUDGET_SCALE=3    # see config.py
export CLINIC_NOW=${CLINIC_NOW:-$(date -d "next monday" +%Y-%m-%dT09:00)}
pkill -f "uvicorn clinic_agent.api:app --port 8791" || true
sleep 2
nohup uv run uvicorn clinic_agent.api:app --port 8791 > "logs/api-$LABEL.log" 2>&1 &
API=$!
trap 'kill $API' EXIT
sleep 6
EVAL_LABEL=$LABEL uv run python evals/sim.py -n "${RUNS:-3}" --quiet ${SCEN:-} > "logs/eval-$LABEL.log" 2>&1 || true
tail -2 "logs/eval-$LABEL.log"
