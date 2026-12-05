#!/usr/bin/env bash
set -euo pipefail
EXP=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_grid3_seed_replicates
PY=/opt/conda/envs/smw/bin/python
cd "$EXP"
exec 9>logs/pipeline.lock
flock -n 9 || { echo "Another seed-replicate pipeline holds the lock"; exit 1; }
$PY scripts/preflight.py > logs/preflight.log 2>&1
$PY scripts/run_generation.py --group main > logs/main_remaining.log 2>&1
$PY scripts/evaluate_runs.py --group main > logs/main_eval.log 2>&1
$PY scripts/analyze_results.py > logs/analyze.log 2>&1
$PY scripts/analyze_replicates.py >> logs/analyze.log 2>&1
printf 'COMPLETE\n' > experiments/PIPELINE_COMPLETE
