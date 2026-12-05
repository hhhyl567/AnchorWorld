#!/bin/bash
set -euo pipefail
PY=/opt/conda/envs/smw/bin/python
SMW=/root/gpufree-data/StyleMorphWorld
EXP=/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_k9_dense/outputs/main
cd "$SMW"
for name in aw_exp_k9_mixed_bb_seed3403 aw_exp_k9_mixed_linear_b_seed3403 aw_exp_k9_mixed_ob_seed3403 aw_exp_dense81_random_ob_seed2025; do
  src="$EXP/$name"
  work="/root/gpufree-data/tmp_obliquework/$name"
  dest="$src/previews_oblique4096"
  if [ -f "$dest/gaussians_scene_oblique.png" ]; then
    echo "SKIP $name"
    continue
  fi
  echo "===== $name ====="
  rm -rf "$work"
  $PY scripts/redecode_from_coords.py --src "$src" --out "$work" --reuse_slat  --decode_mode logit_blend --logit_blend_sigma 16 --logit_blend_emit overlap  --overlap_opacity_mode coverage --overlap_kernel_sigma 0.1
  mkdir -p "$dest"
  $PY scripts/render_tile_previews.py --ply="$work/gaussians_scene.ply" --out="$dest" --res=4096 --views=oblique --world_y_up=True
  rm -rf "$work"
  ls -lh "$dest"
  df -h /root/gpufree-data | tail -1
  echo "DONE $name"
done
echo ALL_OBLIQUE_DONE
