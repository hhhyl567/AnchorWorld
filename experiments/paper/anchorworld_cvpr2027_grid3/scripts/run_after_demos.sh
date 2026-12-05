#!/usr/bin/env bash
set -euo pipefail
PREV=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_k9_dense
EXP=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_grid3
PREV_PID=${1:?Usage: run_after_demos.sh <previous_pipeline_pid>}
cd "$EXP"
exec 9>logs/watcher.lock
flock -n 9 || { echo "Another grid3 watcher holds the lock"; exit 1; }
echo "Waiting for $PREV/experiments/DEMOS_COMPLETE; previous PID=$PREV_PID"
while [[ ! -f "$PREV/experiments/DEMOS_COMPLETE" ]]; do
    if ! kill -0 "$PREV_PID" 2>/dev/null; then
        echo "Previous pipeline ended without DEMOS_COMPLETE; refusing to start grid3"
        exit 1
    fi
    sleep 60
done
if [[ "$(<"$PREV/experiments/DEMOS_COMPLETE")" != "COMPLETE" ]]; then
    echo "Invalid previous completion marker; refusing to start grid3"
    exit 1
fi
echo "Previous demos complete; starting grid3 at $(date --iso-8601=seconds)"
exec bash scripts/run_remaining.sh > logs/pipeline.log 2>&1
