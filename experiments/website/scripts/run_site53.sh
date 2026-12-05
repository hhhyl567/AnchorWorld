#!/bin/bash
cd /root/gpufree-data/StyleMorphWorld
PY=/opt/conda/envs/smw/bin/python
STAGE=/root/gpufree-data/orbit_mp4_new
mkdir -p "$STAGE"

"$PY" - << 'PY'
import json
FLOWERS = ("A long continuous flat flower carpet seen from directly overhead, a low even bed of densely packed blossoms "
           "in vivid red, pink, yellow, orange and purple, all flowers trimmed to the same short height, smooth level top "
           "surface, a single connected band with gentle curves, aerial top-down view on flat ground")
MAPS = {"serpentine": None, "loop": "assets/topology_maps/meander_loop_v1.png", "fork": "assets/topology_maps/meander_fork_v1.png"}
jobs = {
    "flowers_serpentine": ("carpet", "serpentine", ("flowers", FLOWERS)),
    "fork_wall": ("wall", "fork", None),
    "fork_river": ("river", "fork", None),
    "fork_road": ("road", "fork", None),
    "loop_carpet": ("carpet", "loop", None),
    "loop_flowers": ("carpet", "loop", ("flowers", FLOWERS)),
}
for name, (base, guide, cls) in jobs.items():
    cfg = json.load(open(f"configs/demo48_{base}_serpentine.json"))
    cfg["name"] = f"site53_{name}"
    if MAPS[guide]:
        cfg["filaments"]["image"] = MAPS[guide]
    if cls:
        c = cfg["filaments"]["classes"][0]
        c["name"], c["prompt"] = cls
    json.dump(cfg, open(f"configs/site53_{name}.json", "w"), indent=2, ensure_ascii=False)
    print("CFG", name, flush=True)
PY

for c in loop_sakura; do
  cfg=configs/site53_$c.json
  out=outputs/site53_${c}_seed42
  log=$out.log
  free=$(df --output=avail -BG /root/gpufree-data | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 5 ]; then echo "STOP low disk ${free}G before $c"; break; fi
  if [ -f "$STAGE/site53_$c.mp4" ]; then echo "SKIP $c"; continue; fi
  echo "START $c $(date +%H:%M:%S) free=${free}G"
  "$PY" -u -m pipeline.build_anchorworld --config "$cfg" --out "$out" --seed 42 > "$log" 2>&1 || { echo "BUILD_FAIL $c"; tail -20 "$log"; continue; }
  rm -rf "$out/gaussians_scene.splat" "$out"/win_*
  { "$PY" -u scripts/repair_band_ring.py "$out" &&
    rm -f "$out/gaussians_scene.ply" &&
    "$PY" -u scripts/solidify_band_surface.py "$out" &&
    rm -f "$out/gaussians_scene_ringfix.ply" &&
    "$PY" -u scripts/harmonize_band_env.py "$out" --ply gaussians_scene_solid.ply --out gaussians_scene_harm.ply --dump-ref "$out/env_ref_palette.png" &&
    rm -f "$out/gaussians_scene_solid.ply" &&
    "$PY" -u scripts/render_tile_previews.py -p "$out/gaussians_scene_harm.ply" -o "$out/previews_harm"; } >> "$log" 2>&1 || { echo "POST_FAIL $c"; tail -20 "$log"; continue; }
  rm -rf "$out/gaussians_scene.ply" "$out"/win_*
  plyname=gaussians_scene_harm.ply
  case $c in *flowers*)
    { "$PY" -u /tmp/flatten_band_height.py "$out" &&
      rm -f "$out/gaussians_scene_harm.ply" &&
      "$PY" -u scripts/render_tile_previews.py -p "$out/gaussians_scene_flat.ply" -o "$out/previews_flat"; } >> "$log" 2>&1 || { echo "FLAT_FAIL $c"; tail -20 "$log"; continue; }
    grep -E '^columns' "$log" | tail -1
    plyname=gaussians_scene_flat.ply ;;
  esac
  echo "DONE $c $(date +%H:%M:%S) free=$(df -h --output=avail /root/gpufree-data | tail -1)"
  OUT_DIR="$STAGE" PLY_NAME=$plyname "$PY" -u /tmp/render_orbit_mp4.py "site53_$c=$out" >> "$log" 2>&1 && echo "MP4_OK $c" || echo "MP4_FAIL $c"
  free=$(df --output=avail -BG /root/gpufree-data | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 7 ]; then rm -f "$out/$plyname"; echo "DROPPED_PLY $c (free ${free}G)"; fi
done
echo ALL_SITE53_DONE
