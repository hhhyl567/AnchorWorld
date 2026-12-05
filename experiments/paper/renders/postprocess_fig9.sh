#!/bin/bash
set -euo pipefail
PY=/opt/conda/envs/smw/bin/python
SMW=/root/gpufree-data/StyleMorphWorld
cd "$SMW"
mkdir -p /root/gpufree-data/tmp_postdec
process() {
  local name="$1" harm_in="$2" do_solid="$3"
  local src="$SMW/outputs/$name"
  echo "===== $name ====="
  if [ ! -f "$src/gaussians_scene.ply" ]; then
    if [ -f "/root/gpufree-data/tmp_appendix4096/${name%%_*}/gaussians_scene.ply" ] && [ "$name" = "demo30_road_loop_seed42" ]; then
      cp -a /root/gpufree-data/tmp_appendix4096/road/gaussians_scene.ply "$src/gaussians_scene.ply"
    else
      rm -rf "/root/gpufree-data/tmp_postdec/$name"
      $PY scripts/redecode_from_coords.py --src "$src" --out "/root/gpufree-data/tmp_postdec/$name" --reuse_slat  --decode_mode logit_blend --logit_blend_sigma 16 --logit_blend_emit overlap  --overlap_opacity_mode coverage --overlap_kernel_sigma 0.1
      cp -a "/root/gpufree-data/tmp_postdec/$name/gaussians_scene.ply" "$src/gaussians_scene.ply"
      rm -rf "/root/gpufree-data/tmp_postdec/$name"
    fi
  fi
  $PY scripts/repair_band_ring.py "$src"
  if [ "$do_solid" = "yes" ]; then
    $PY scripts/solidify_band_surface.py "$src" --ply gaussians_scene_ringfix.ply
  fi
  $PY scripts/harmonize_band_env.py "$src" --ply "$harm_in" --adapt-max 4
  mkdir -p "$src/previews_harm4096"
  $PY scripts/render_tile_previews.py --ply="$src/gaussians_scene_harm.ply" --out="$src/previews_harm4096" --res=4096 --views=top,oblique --world_y_up=True
  rm -f "$src/gaussians_scene.ply" "$src/gaussians_scene_ringfix.ply" "$src/gaussians_scene_solid.ply" "$src/gaussians_scene_harm.ply" "$src/gaussians_scene.splat"
  ls -lh "$src/previews_harm4096"
  echo "DONE $name"
}
process demo30_road_loop_seed42 gaussians_scene_ringfix.ply no
process demo33_river_loop_harmonic_seed42 gaussians_scene_solid.ply yes
process demo35_wall_loop_latest_seed42 gaussians_scene_solid.ply yes
echo ALL_POST_DONE
