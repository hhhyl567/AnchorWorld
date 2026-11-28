#!/usr/bin/env bash
# Three text-to-3D AnchorWorld OT tests: 1x6 neon->forest, 1x6 desert->valley, 6x6 diagonal.
set -uo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate smw
cd /root/gpufree-data/StyleMorphWorld
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

LOG=outputs/neon_desert_tests.log
mkdir -p outputs
exec > >(tee -a "$LOG") 2>&1

EXPS=(
  "configs/anchorworld_1x6_neoncity_forestmtn_text3d_ot.json|outputs/anchorworld_1x6_neoncity_forestmtn_text3d_ot"
  "configs/anchorworld_1x6_desert_valley_text3d_ot.json|outputs/anchorworld_1x6_desert_valley_text3d_ot"
  "configs/anchorworld_6x6_neoncity_forestmtn_diag_text3d_ot.json|outputs/anchorworld_6x6_neoncity_forestmtn_diag_text3d_ot"
)

echo "[tests] start $(date -Is)"
for item in "${EXPS[@]}"; do
  CFG="${item%%|*}"
  OUT="${item##*|}"
  echo "============================================================"
  echo "[tests] BEGIN $(date -Is) cfg=$CFG out=$OUT"
  t0=$(date +%s)
  python -m pipeline.build_anchorworld --config "$CFG" --out "$OUT"
  rc=$?
  t1=$(date +%s)
  echo "[tests] END   $(date -Is) rc=$rc wall=$((t1-t0))s out=$OUT"
  if [[ $rc -eq 0 ]]; then
    python scripts/render_tile_previews.py \
      --ply "$OUT/gaussians_scene.ply" \
      --out "$OUT/previews" --res 800 --world_y_up \
      --views top,high,oblique,oblique2,low,side 2>&1 | tail -3
  fi
done
echo "[tests] all finished $(date -Is)"
