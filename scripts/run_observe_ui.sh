#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source /opt/conda/etc/profile.d/conda.sh
conda activate smw
exec python -m ui.observe "$@"
