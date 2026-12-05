#!/usr/bin/env bash
set -euo pipefail
EXP=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_tile_semantics
PY=/opt/conda/envs/smw/bin/python
cd "$EXP"
exec 9>logs/pipeline.lock
flock -n 9 || { echo "Another tile-semantics pipeline holds the lock"; exit 1; }
$PY scripts/run_tile_semantics.py > logs/tile_semantics.log 2>&1
$PY scripts/aggregate_tile_semantics.py > logs/tile_aggregate.log 2>&1
printf 'COMPLETE\n' > experiments/TILE_SEMANTICS_COMPLETE
