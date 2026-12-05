#!/usr/bin/env bash
set -euo pipefail
EXP=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_k9_dense
PY=/opt/conda/envs/smw/bin/python
cd "$EXP"
exec 9>logs/pipeline.lock
flock -n 9 || { echo "Another K9/dense pipeline holds the lock"; exit 1; }
$PY scripts/run_demos.py > logs/run_demos.log 2>&1
