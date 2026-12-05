#!/bin/bash
set -u
PY=/opt/conda/envs/smw/bin/python
SMW=/root/gpufree-data/StyleMorphWorld
OUT=/root/gpufree-data/tmp_appendix4096
mkdir -p "$OUT"
cd "$SMW"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_one() {
  local name="$1" src="$2" views="$3"
  shift 3
  local dest="$OUT/$name"
  local marker="$dest/previews_4096/DONE"
  if [ -f "$marker" ]; then
    echo "SKIP $name"
    return 0
  fi
  echo "==== $(date) REDECODE $name"
  $PY scripts/redecode_from_coords.py --src "$src" --out "$dest" --reuse_slat "$@"
  echo "==== $(date) RENDER $name $views"
  $PY scripts/render_tile_previews.py \
    --ply "$dest/gaussians_scene.ply" \
    --out "$dest/previews_4096" \
    --res 4096 \
    --views "$views" \
    --world_y_up True
  if [ "${name#dec_}" != "$name" ]; then
    $PY /tmp/render_decoder_maps.py "$dest/gaussians_scene.ply" "$dest/previews_4096"
  fi
  rm -f "$dest/gaussians_scene.ply" "$dest/gaussians_scene.splat"
  touch "$marker"
  echo "==== $(date) DONE $name"
}

K9=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_k9_dense/outputs/main
FLAGS=(--decode_mode logit_blend --logit_blend_emit overlap --overlap_opacity_mode coverage --logit_blend_sigma 16)
run_one k9_bb "$K9/aw_exp_k9_mixed_bb_seed2025" top "${FLAGS[@]}"
run_one k9_linear_b "$K9/aw_exp_k9_mixed_linear_b_seed2025" top "${FLAGS[@]}"
run_one k9_ob "$K9/aw_exp_k9_mixed_ob_seed2025" top "${FLAGS[@]}"
run_one dense81 "$K9/aw_exp_dense81_random_ob_seed2025" top "${FLAGS[@]}"

SM=/root/gpufree-data/StyleMorphWorld/outputs
run_one road "$SM/demo30_road_loop_seed42" "top,oblique" "${FLAGS[@]}"
run_one river "$SM/demo33_river_loop_harmonic_seed42" "top,oblique" "${FLAGS[@]}"
run_one wall "$SM/demo35_wall_loop_latest_seed42" "top,oblique" "${FLAGS[@]}"

# Decoder shares the case01 city-oldtown SLAT. Stage it once.
STAGE=$OUT/dec_src
if [ ! -f "$STAGE/cache/world_slat.pt" ]; then
  rm -rf "$STAGE"
  mkdir -p "$STAGE"
  cp -a /root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_v2/outputs/decoder/aw_decoder_v2_case01_city_oldtown_A_seed2025/. "$STAGE/"
  cp -a /root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_v2/outputs/stage/aw_exp_v2_case01_city_oldtown_oo_seed2025/cache/world_slat.pt "$STAGE/cache/world_slat.pt"
fi
run_one dec_A "$STAGE" oblique --decode_mode voronoi
run_one dec_B "$STAGE" oblique --decode_mode overlap --overlap_opacity_mode multiply
run_one dec_C "$STAGE" oblique --decode_mode overlap --overlap_opacity_mode coverage
run_one dec_D "$STAGE" oblique --decode_mode logit_blend --logit_blend_emit tile --logit_blend_sigma 16
run_one dec_E "$STAGE" oblique --decode_mode logit_blend --logit_blend_emit overlap --overlap_opacity_mode coverage --logit_blend_sigma 16
echo ALL_RENDERS_DONE
