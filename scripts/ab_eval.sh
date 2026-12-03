#!/usr/bin/env bash
# Clean A/B: v1 (no code read-back check) vs v2 (check on), same scenarios and runs.
set -u
cd "$(dirname "$0")/.."
RUNS=${RUNS:-3}
for variant in v1:0 v2:1; do
  label=${variant%%:*}; flag=${variant##*:}
  pkill -f "[u]vicorn clinic_agent.api:app --port 8791"; sleep 2
  READBACK_CHECK=$flag nohup uv run uvicorn clinic_agent.api:app --port 8791 > logs/api-$label.log 2>&1 &
  sleep 5
  EVAL_LABEL=$label uv run python evals/sim.py -n "$RUNS" --quiet > logs/eval-$label.log 2>&1
  tail -2 logs/eval-$label.log
done
