#!/bin/bash
cd /root/gpufree-data/StyleMorphWorld
PY=/opt/conda/envs/smw/bin/python
STAGE=/root/gpufree-data/orbit_mp4_new
mkdir -p "$STAGE"

[ -f configs/color52_sakura.json ] || "$PY" - << 'PY'
import json
RIVER = ("A long continuous smooth river seen from directly overhead, clear bright turquoise glacial water, "
         "a single connected continuous channel with gentle curves, aerial top-down view on flat ground")
themes = {
  "autumn_winter": ("river", "river", RIVER,
    "An autumn maple forest viewed straight down from above, dense tree canopies in vivid red, orange and golden yellow foliage, fallen leaves on the ground, soft warm daylight, wide aerial terrain map, continuous canopy without circular clearings",
    "A snow-covered pine forest viewed straight down from above, dark green evergreen trees dusted with white snow, snowy white ground between the trees, crisp bright winter daylight, wide aerial terrain map"),
  "desert_oasis": ("river", "river", RIVER,
    "Golden desert sand dunes viewed from high above, smooth rippled dunes in warm gold and amber sand, a few scattered dry rocks, bright warm sunlight, wide aerial desert terrain map",
    "A lush tropical oasis viewed straight down from above, dense green palm trees and vivid green vegetation, small clear pools, bright sunlight, wide aerial terrain map"),
  "provence": ("road", "road",
    "A long continuous flat dirt road seen from directly overhead, smooth packed light cream and beige gravel surface, a single connected road with gentle curves, aerial top-down view on flat ground",
    "Lavender fields in Provence viewed straight down from above, long parallel rows of vivid purple lavender, thin green hedges between the fields, warm summer daylight, wide aerial farmland terrain map",
    "A Mediterranean village viewed from high above, clusters of houses with terracotta orange tiled roofs and cream stone walls, narrow streets and olive trees, warm sunny daylight, wide aerial village terrain map"),
  "sakura": ("road", "path",
    "A long continuous stone garden path seen from directly overhead, flat pale grey paving stones, a single connected path with gentle curves, aerial top-down view on flat ground",
    "A cherry blossom park viewed straight down from above, dense trees covered with soft pink sakura blossoms, light green lawns with fallen petals, bright spring daylight, wide aerial terrain map, continuous canopy without circular clearings",
    "A traditional Japanese village viewed from high above, wooden houses with dark grey tiled roofs, small gardens with green trees, narrow lanes, bright spring daylight, wide aerial village terrain map"),
}
for name, (base, cls, sprompt, pa, pb) in themes.items():
    cfg = json.load(open(f"configs/demo48_{base}_serpentine.json"))
    cfg["name"] = f"color52_{name}"
    assert len(cfg["anchors"]) == 2
    for a, (aid, p) in zip(cfg["anchors"], ((name + "_a", pa), (name + "_b", pb))):
        a["id"] = a["label"] = aid
        a["prompt"] = p
    cfg["filaments"]["geo"].pop("env_coords_cache", None)
    c = cfg["filaments"]["classes"][0]
    c["name"], c["prompt"] = cls, sprompt
    json.dump(cfg, open(f"configs/color52_{name}.json", "w"), indent=2, ensure_ascii=False)
    print("CFG", name)
PY

for c in autumn_winter desert_oasis provence sakura; do
  cfg=configs/color52_$c.json
  out=outputs/color52_${c}_seed42
  log=$out.log
  free=$(df --output=avail -BG /root/gpufree-data | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 5 ]; then echo "STOP low disk ${free}G before $c"; break; fi
  if [ -f "$STAGE/$c.mp4" ]; then echo "SKIP $c"; continue; fi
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
  echo "DONE $c $(date +%H:%M:%S) free=$(df -h --output=avail /root/gpufree-data | tail -1)"
  OUT_DIR="$STAGE" "$PY" -u /tmp/render_orbit_mp4.py "$c=$out" >> "$log" 2>&1 && echo "MP4_OK $c" || echo "MP4_FAIL $c"
  free=$(df --output=avail -BG /root/gpufree-data | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 6 ]; then rm -f "$out/gaussians_scene_harm.ply"; echo "DROPPED_PLY $c (free ${free}G)"; fi
done
echo ALL_COLOR52_DONE
