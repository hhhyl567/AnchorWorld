#!/bin/bash
cd /root/gpufree-data/StyleMorphWorld
PY=/opt/conda/envs/smw/bin/python
MAP=assets/topology_maps/meander_loop_v1.png

rm -rf outputs/demo50_tulips_serpentine_seed42 outputs/demo50_tulips_serpentine_seed42.*.log configs/demo50_tulips_serpentine.json
rm -rf outputs/demo50_lava_serpentine_seed42/win_* outputs/demo50_lavender_serpentine_seed42/win_*
echo "CLEANED free=$(df -h --output=avail /root/gpufree-data | tail -1)"

"$PY" -u /tmp/render_orbits.py full 2.0 lava,lavender && echo ORBITS_SERP_OK || echo ORBITS_SERP_FAIL

for c in wall road river lava; do
  cfg=configs/site_loop_${c}.json
  out=outputs/site_loop_${c}_seed42
  if [ "$c" = lava ]; then base=configs/demo50_lava_serpentine.json; else base=configs/demo48_${c}_serpentine.json; fi
  "$PY" - "$base" "$cfg" "site_loop_$c" "$MAP" << 'PY'
import json, sys
base, out, name, img = sys.argv[1:]
cfg = json.load(open(base))
cfg["name"] = name
cfg["filaments"]["image"] = img
json.dump(cfg, open(out, "w"), indent=2, ensure_ascii=False)
PY
  free=$(df --output=avail -BG /root/gpufree-data | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 5 ]; then echo "STOP low disk ${free}G before $c"; break; fi
  if [ -f "$out/gaussians_scene_harm.ply" ]; then echo "SKIP $c"; continue; fi
  echo "START $c $(date +%H:%M:%S) free=${free}G"
  log=$out.log
  "$PY" -u -m pipeline.build_anchorworld --config "$cfg" --out "$out" --seed 42 > "$log" 2>&1 || { echo "BUILD_FAIL $c"; tail -20 "$log"; continue; }
  rm -f "$out/gaussians_scene.splat"
  { "$PY" -u scripts/repair_band_ring.py "$out" &&
    "$PY" -u scripts/solidify_band_surface.py "$out" &&
    rm -f "$out/gaussians_scene_ringfix.ply" &&
    "$PY" -u scripts/harmonize_band_env.py "$out" --ply gaussians_scene_solid.ply --out gaussians_scene_harm.ply --dump-ref "$out/env_ref_palette.png" &&
    rm -f "$out/gaussians_scene_solid.ply" &&
    "$PY" -u scripts/render_tile_previews.py -p "$out/gaussians_scene_harm.ply" -o "$out/previews_harm"; } >> "$log" 2>&1 || { echo "POST_FAIL $c"; tail -20 "$log"; continue; }
  rm -rf "$out/gaussians_scene.ply" "$out"/win_*
  echo "DONE $c $(date +%H:%M:%S) free=$(df -h --output=avail /root/gpufree-data | tail -1)"
  "$PY" -u /tmp/render_orbits.py full 2.0 loop-$c > "$out.orbit.log" 2>&1 && echo "ORBIT_OK $c" || echo "ORBIT_FAIL $c"
done
echo ALL_LOOP51_DONE
