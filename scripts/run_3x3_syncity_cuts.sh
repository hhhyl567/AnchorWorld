#!/usr/bin/env bash
# 3x3 with SynCity z-preserving cuts (Build28)
# 与 run_3x3_images.sh 唯一差别是 config: 打开 blend.use_syncity_cuts。
set -euo pipefail

cd "$(dirname "$0")/.."

python -m pipeline.build_world \
    --config configs/3x3_syncity_cuts.json \
    --out outputs/3x3_syncity_cuts \
    "$@"
