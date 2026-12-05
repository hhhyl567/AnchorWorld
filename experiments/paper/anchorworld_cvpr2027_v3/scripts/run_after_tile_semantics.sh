#!/usr/bin/env bash
set -euo pipefail
PREV=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_tile_semantics
EXP=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_v3
PREV_PID=${1:?Usage: run_after_tile_semantics.sh <previous_pipeline_pid>}
cd "$EXP"
exec 9>logs/watcher.lock
flock -n 9 || { echo "Another V3 watcher holds the lock"; exit 1; }
echo "Waiting for $PREV/experiments/TILE_SEMANTICS_COMPLETE; previous PID=$PREV_PID"
while [[ ! -f "$PREV/experiments/TILE_SEMANTICS_COMPLETE" ]]; do
    if ! kill -0 "$PREV_PID" 2>/dev/null; then
        echo "Tile-semantics pipeline ended without completion; refusing to start V3"
        exit 1
    fi
    sleep 60
done
if [[ "$(<"$PREV/experiments/TILE_SEMANTICS_COMPLETE")" != "COMPLETE" ]]; then
    echo "Invalid tile-semantics completion marker; refusing to start V3"
    exit 1
fi
echo "Tile semantics complete; starting V3 at $(date --iso-8601=seconds)"
exec bash scripts/run_remaining.sh > logs/pipeline.log 2>&1
