#!/usr/bin/env bash
# Re-run all 4 scenarios x {ot, blend} with seed=777, timed.
set -uo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate smw
cd /root/gpufree-data/StyleMorphWorld
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
LOG=outputs/seed777_all.log; mkdir -p outputs; exec > >(tee -a "$LOG") 2>&1

NAMES=(
  anchorworld_1x6_neoncity_forestmtn_text3d_ot_seed777
  anchorworld_1x6_neoncity_forestmtn_text3d_blend_seed777
  anchorworld_1x6_desert_valley_text3d_ot_seed777
  anchorworld_1x6_desert_valley_text3d_blend_seed777
  anchorworld_6x6_neoncity_forestmtn_diag_text3d_ot_seed777
  anchorworld_6x6_neoncity_forestmtn_diag_text3d_blend_seed777
  anchorworld_6x6_desert_valley_diag_text3d_ot_seed777
  anchorworld_6x6_desert_valley_diag_text3d_blend_seed777
)
echo "[s777] start $(date -Is)"
for n in "${NAMES[@]}"; do
  CFG="configs/$n.json"; OUT="outputs/$n"
  echo "============================================================"
  echo "[s777] BEGIN $(date -Is) $n"
  t0=$(date +%s)
  python -m pipeline.build_anchorworld --config "$CFG" --out "$OUT"
  rc=$?; t1=$(date +%s)
  echo "[s777] END   $(date -Is) rc=$rc wall=$((t1-t0))s $n"
  if [[ $rc -eq 0 ]]; then
    python scripts/render_tile_previews.py --ply "$OUT/gaussians_scene.ply" \
      --out "$OUT/previews" --res 800 --world_y_up \
      --views top,high,oblique,oblique2,low,side 2>&1 | tail -1
  fi
done
echo "[s777] all finished $(date -Is)"
