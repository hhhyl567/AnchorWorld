#!/usr/bin/env bash
# Run four OT text-to-3D 1x6 experiments (scheme A).
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate smw
cd /root/gpufree-data/StyleMorphWorld
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

LOG=outputs/ot_text3d_batch.log
mkdir -p outputs
exec > >(tee -a "$LOG") 2>&1

EXPS=(
  "configs/anchorworld_1x6_forest_desert_text3d_ot.json|outputs/anchorworld_1x6_forest_desert_text3d_ot"
  "configs/anchorworld_1x6_skyscraper_castle_text3d_ot.json|outputs/anchorworld_1x6_skyscraper_castle_text3d_ot"
  "configs/anchorworld_1x6_spring_winter_text3d_ot.json|outputs/anchorworld_1x6_spring_winter_text3d_ot"
  "configs/anchorworld_1x6_volcano_snow_text3d_ot.json|outputs/anchorworld_1x6_volcano_snow_text3d_ot"
)

echo "[ot-batch] start $(date -Is)"
for item in "${EXPS[@]}"; do
  CFG="${item%%|*}"
  OUT="${item##*|}"
  echo "============================================================"
  echo "[ot-batch] $(date -Is) cfg=$CFG out=$OUT"
  python -m pipeline.build_anchorworld --config "$CFG" --out "$OUT"
  python scripts/render_tile_previews.py \
    --ply "$OUT/gaussians_scene.ply" \
    --out "$OUT/previews" --res 800 --world_y_up
  echo "[ot-batch] done $OUT"
done
echo "[ot-batch] all finished $(date -Is)"
