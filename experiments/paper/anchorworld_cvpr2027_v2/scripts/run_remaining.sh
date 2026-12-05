#!/usr/bin/env bash
set -euo pipefail
EXP=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_v2
PY=/opt/conda/envs/smw/bin/python
cd "$EXP"
mkdir -p logs
exec 9>logs/pipeline.lock
flock -n 9 || { echo "Another V2 pipeline holds the lock"; exit 1; }

$PY scripts/preflight.py > logs/preflight.log 2>&1
$PY scripts/run_generation.py --group main > logs/main_remaining.log 2>&1
$PY scripts/evaluate_runs.py --group main > logs/main_eval.log 2>&1
$PY scripts/analyze_results.py > logs/analyze.log 2>&1
$PY scripts/run_cost.py > logs/cost_runner.log 2>&1
$PY scripts/analyze_cost.py >> logs/analyze.log 2>&1
$PY scripts/run_generation.py --group stage > logs/stage_runner.log 2>&1
$PY scripts/evaluate_runs.py --group stage > logs/stage_eval.log 2>&1
$PY scripts/run_decoder.py > logs/decoder_runner.log 2>&1
$PY scripts/analyze_results.py >> logs/analyze.log 2>&1
$PY scripts/make_gallery.py > logs/gallery.log 2>&1
$PY scripts/prepare_blind_study.py > logs/blind_study.log 2>&1
$PY scripts/prepare_syncity.py > logs/syncity.log 2>&1
printf 'COMPLETE\n' > experiments/PIPELINE_COMPLETE
