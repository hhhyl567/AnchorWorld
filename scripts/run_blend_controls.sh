#!/usr/bin/env bash
# Blend (linear-interpolation) control runs, same seed=123 as the OT runs, for A/B comparison.
set -uo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate smw
cd /root/gpufree-data/StyleMorphWorld
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

LOG=outputs/blend_controls.log
mkdir -p outputs
exec > >(tee -a "$LOG") 2>&1

EXPS=(
  "configs/anchorworld_1x6_neoncity_forestmtn_text3d_blend_seed123.json|outputs/anchorworld_1x6_neoncity_forestmtn_text3d_blend_seed123"
  "configs/anchorworld_1x6_desert_valley_text3d_blend_seed123.json|outputs/anchorworld_1x6_desert_valley_text3d_blend_seed123"
  "configs/anchorworld_6x6_neoncity_forestmtn_diag_text3d_blend_seed123.json|outputs/anchorworld_6x6_neoncity_forestmtn_diag_text3d_blend_seed123"
  "configs/anchorworld_6x6_desert_valley_diag_text3d_blend_seed123.json|outputs/anchorworld_6x6_desert_valley_diag_text3d_blend_seed123"
)

echo "[blend] start $(date -Is)"
for item in "${EXPS[@]}"; do
  CFG="${item%%|*}"; OUT="${item##*|}"
  echo "============================================================"
  echo "[blend] BEGIN $(date -Is) cfg=$CFG out=$OUT"
  t0=$(date +%s)
  python -m pipeline.build_anchorworld --config "$CFG" --out "$OUT"
  rc=$?; t1=$(date +%s)
  echo "[blend] END   $(date -Is) rc=$rc wall=$((t1-t0))s out=$OUT"
  if [[ $rc -eq 0 ]]; then
    python scripts/render_tile_previews.py --ply "$OUT/gaussians_scene.ply" \
      --out "$OUT/previews" --res 800 --world_y_up \
      --views top,high,oblique,oblique2,low,side 2>&1 | tail -2
  fi
done
echo "[blend] all finished $(date -Is)"
