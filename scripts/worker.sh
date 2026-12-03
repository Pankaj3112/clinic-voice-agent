#!/usr/bin/env bash
# Start the voice worker in the background (log: logs/agent-dev.log).
cd "$(dirname "$0")/.."
nohup uv run python -m clinic_agent.agent dev > logs/agent-dev.log 2>&1 &
for _ in $(seq 1 40); do grep -q "registered worker" logs/agent-dev.log && echo registered && exit 0; sleep 2; done
echo "not registered"; tail -20 logs/agent-dev.log; exit 1
