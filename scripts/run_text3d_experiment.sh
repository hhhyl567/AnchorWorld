#!/usr/bin/env bash
# Wait for TRELLIS-text-large weights, then run 1x6 text-to-3D AnchorWorld experiment.
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate smw
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

ROOT="/root/gpufree-data/StyleMorphWorld"
CKPT_DIR="/root/gpufree-data/models/TRELLIS-text-large/ckpts"
SLAT="$CKPT_DIR/slat_flow_txt_dit_L_64l8p2_fp16.safetensors"
LOG="$ROOT/outputs/text3d_bootstrap.log"
OUT="$ROOT/outputs/anchorworld_1x6_volcano_snow_text3d"
CFG="$ROOT/configs/anchorworld_1x6_volcano_snow_text3d.json"

mkdir -p "$(dirname "$LOG")"
exec > >(tee -a "$LOG") 2>&1

echo "[bootstrap] $(date -Is) waiting for $SLAT ..."
while [[ ! -f "$SLAT" ]] || [[ $(stat -c%s "$SLAT" 2>/dev/null || echo 0) -lt 1150000000 ]]; do
  sz=$(stat -c%s "$SLAT" 2>/dev/null || echo 0)
  echo "[bootstrap] slat ckpt ${sz} bytes (need >=1150000000) ..."
  sleep 30
done
echo "[bootstrap] weights ready ($(stat -c%s "$SLAT") bytes)"

cd "$ROOT"
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1

if [[ ! -f /root/gpufree-data/models/clip-vit-large-patch14/model.safetensors ]]; then
  echo "[bootstrap] prefetching CLIP via hf-mirror ..."
  bash "$ROOT/scripts/download_clip_mirror.sh" || echo "[bootstrap] CLIP prefetch failed — pipeline will retry"
fi

echo "[bootstrap] starting build_anchorworld text3d ..."
python -m pipeline.build_anchorworld --config "$CFG" --out "$OUT"

python scripts/render_tile_previews.py \
  --ply "$OUT/gaussians_scene.ply" \
  --out "$OUT/previews" --res 800 --world_y_up \
  --views top,high,oblique,oblique2,low,side,side_neg,front,back

echo "[bootstrap] done $(date -Is)"
echo "[bootstrap] Lab: http://localhost:7862/ run=$OUT"
