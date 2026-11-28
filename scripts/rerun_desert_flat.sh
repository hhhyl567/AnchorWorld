#!/usr/bin/env bash
# Re-run the 8 desert/valley scenarios after switching prompts to flat-aerial-terrain.
set -uo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate smw
cd /root/gpufree-data/StyleMorphWorld
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=outputs/seed_compare.log; exec > >(tee -a "$LOG") 2>&1

# clear old (planet-prompt) outputs first
for s in 1x6_desert_valley_text3d 6x6_desert_valley_diag_text3d; do
  for S in 2025 888; do for m in blend ot; do
    d="outputs/anchorworld_${s}_${m}_seed${S}"; [ -d "$d" ] && rm -rf "$d" && echo "cleared $d"
  done; done
done

NAMES=(
  anchorworld_1x6_desert_valley_text3d_blend_seed2025
  anchorworld_1x6_desert_valley_text3d_ot_seed2025
  anchorworld_1x6_desert_valley_text3d_blend_seed888
  anchorworld_1x6_desert_valley_text3d_ot_seed888
  anchorworld_6x6_desert_valley_diag_text3d_blend_seed2025
  anchorworld_6x6_desert_valley_diag_text3d_ot_seed2025
  anchorworld_6x6_desert_valley_diag_text3d_blend_seed888
  anchorworld_6x6_desert_valley_diag_text3d_ot_seed888
)
echo "[rerun-flat] start $(date -Is)"
for n in "${NAMES[@]}"; do
  echo "=== $n ==="
  t0=$(date +%s)
  python -m pipeline.build_anchorworld --config "configs/$n.json" --out "outputs/$n"
  rc=$?; t1=$(date +%s); echo "[cmp] END   $(date -Is) rc=$rc wall=$((t1-t0))s $n"
  if [[ $rc -eq 0 ]]; then
    python scripts/render_tile_previews.py --ply "outputs/$n/gaussians_scene.ply" \
      --out "outputs/$n/previews" --res 800 --world_y_up --views top >/dev/null 2>&1
  fi
done
echo "[rerun-flat] all finished $(date -Is)"
