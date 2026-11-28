#!/usr/bin/env bash
set -uo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate smw
cd /root/gpufree-data/StyleMorphWorld
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
LOG=outputs/diag_compare.log; exec > >(tee -a "$LOG") 2>&1
NAMES=(diag_h_1x6_desert_valley_ot_seed314 diag_v_6x1_desert_valley_ot_seed314 solo_desert_object_seed314 solo_desert_flat_seed314)
echo "[diag] start $(date -Is)"
for n in "${NAMES[@]}"; do
  echo "================ $n ================"
  t0=$(date +%s)
  python -m pipeline.build_anchorworld --config "configs/$n.json" --out "outputs/$n"
  rc=$?; t1=$(date +%s); echo "[diag] $n rc=$rc wall=$((t1-t0))s"
  if [[ $rc -eq 0 ]]; then
    python scripts/render_tile_previews.py --ply "outputs/$n/gaussians_scene.ply" \
      --out "outputs/$n/previews" --res 800 --world_y_up --views top,oblique,side 2>&1 | tail -1
  fi
done
echo "[diag] all finished $(date -Is)"
