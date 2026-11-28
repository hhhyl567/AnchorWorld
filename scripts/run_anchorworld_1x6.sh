#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source /opt/conda/etc/profile.d/conda.sh
conda activate smw
CFG="${1:-configs/anchorworld_1x6_volcano_snow.json}"
OUT="${2:-outputs/anchorworld_1x6_volcano_snow}"
python -m pipeline.build_anchorworld --config "$CFG" --out "$OUT" ${EXTRA:-}
