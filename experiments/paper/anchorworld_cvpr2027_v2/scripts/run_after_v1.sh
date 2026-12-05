#!/usr/bin/env bash
set -euo pipefail
V1=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027
V2=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_v2
V1_PID=${1:?Usage: run_after_v1.sh <v1_pipeline_pid>}
cd "$V2"
mkdir -p logs
exec 9>logs/watcher.lock
flock -n 9 || { echo "Another V2 watcher holds the lock"; exit 1; }

echo "Waiting for $V1/experiments/PIPELINE_COMPLETE; V1 PID=$V1_PID"
while [[ ! -f "$V1/experiments/PIPELINE_COMPLETE" ]]; do
    if ! kill -0 "$V1_PID" 2>/dev/null; then
        echo "V1 ended without PIPELINE_COMPLETE; refusing to start V2"
        exit 1
    fi
    sleep 60
done
if [[ "$(<"$V1/experiments/PIPELINE_COMPLETE")" != "COMPLETE" ]]; then
    echo "Invalid V1 completion marker; refusing to start V2"
    exit 1
fi
echo "V1 complete; starting V2 at $(date --iso-8601=seconds)"
exec bash scripts/run_remaining.sh > logs/pipeline.log 2>&1
