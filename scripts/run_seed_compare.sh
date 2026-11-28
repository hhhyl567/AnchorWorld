#!/usr/bin/env bash
# 2 seeds (2025,888) x 4 scenarios x {blend,ot}; render top view; time each.
set -uo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate smw
cd /root/gpufree-data/StyleMorphWorld
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
LOG=outputs/seed_compare.log; mkdir -p outputs; exec > >(tee -a "$LOG") 2>&1

SCEN=(
  anchorworld_1x6_neoncity_forestmtn_text3d
  anchorworld_1x6_desert_valley_text3d
  anchorworld_6x6_neoncity_forestmtn_diag_text3d
  anchorworld_6x6_desert_valley_diag_text3d
)
echo "[cmp] start $(date -Is)"
for s in "${SCEN[@]}"; do
  for S in 2025 888; do
    for m in blend ot; do
      n="${s}_${m}_seed${S}"
      CFG="configs/$n.json"; OUT="outputs/$n"
      echo "============================================================"
      echo "[cmp] BEGIN $(date -Is) $n"
      t0=$(date +%s)
      python -m pipeline.build_anchorworld --config "$CFG" --out "$OUT"
      rc=$?; t1=$(date +%s)
      echo "[cmp] END   $(date -Is) rc=$rc wall=$((t1-t0))s $n"
      if [[ $rc -eq 0 ]]; then
        python scripts/render_tile_previews.py --ply "$OUT/gaussians_scene.ply" \
          --out "$OUT/previews" --res 800 --world_y_up --views top 2>&1 | tail -1
      fi
    done
  done
done
echo "[cmp] all finished $(date -Is)"
