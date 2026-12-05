#!/bin/bash
cd /root/gpufree-data/StyleMorphWorld
PY=/opt/conda/envs/smw/bin/python
BASE=configs/demo48_carpet_serpentine.json

make_cfg() {
  "$PY" - "$BASE" "configs/demo50_$1_serpentine.json" "demo50_$1_serpentine" "$1" "$2" << 'PY'
import json, sys
base, out, name, cls, prompt = sys.argv[1:]
cfg = json.load(open(base))
cfg["name"] = name
assert len(cfg["filaments"]["classes"]) == 1
cfg["filaments"]["classes"][0]["name"] = cls
cfg["filaments"]["classes"][0]["prompt"] = prompt
json.dump(cfg, open(out, "w"), indent=2, ensure_ascii=False)
print("CFG", out)
PY
}

make_cfg tulips "A long continuous flat bed of vivid tulips seen from directly overhead, densely packed bright pink, red and yellow tulip blossoms covering the whole strip, very few visible leaves, a single connected flower bed with gentle curves, aerial top-down view on flat ground"
make_cfg lavender "A long continuous flat strip of lavender field seen from directly overhead, dense rows of vivid purple lavender flowers, a single connected purple band with gentle curves, aerial top-down view on flat ground"
make_cfg lava "A long continuous river of molten lava seen from directly overhead, glowing bright orange and red lava flow with dark cooled crust edges, a single connected lava channel with gentle curves, aerial top-down view on flat ground"
make_cfg cherry "A long continuous row of cherry blossom trees seen from directly overhead, dense pink blossoms covering the tree canopies, a single connected band of pink trees with gentle curves, aerial top-down view on flat ground"
make_cfg maple "A long continuous row of autumn maple trees seen from directly overhead, vivid red and orange foliage covering the canopies, a single connected band of trees with gentle curves, aerial top-down view on flat ground"

for c in tulips lavender lava cherry maple; do
  out=outputs/demo50_${c}_serpentine_seed42
  free=$(df --output=avail -BG /root/gpufree-data | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 6 ]; then echo "STOP low disk ${free}G before $c"; break; fi
  if [ -f "$out/gaussians_scene_harm.ply" ]; then echo "SKIP $c"; continue; fi
  echo "START $c $(date +%H:%M:%S) free=${free}G"
  "$PY" -u -m pipeline.build_anchorworld --config configs/demo50_${c}_serpentine.json --out "$out" --seed 42 > "$out.build.log" 2>&1 || { echo "BUILD_FAIL $c"; tail -20 "$out.build.log"; continue; }
  "$PY" -u scripts/postprocess_run.py "$out" > "$out.post.log" 2>&1 || { echo "POST_FAIL $c"; tail -20 "$out.post.log"; continue; }
  rm -f "$out/gaussians_scene.ply" "$out/gaussians_scene.splat" "$out/gaussians_scene_ringfix.ply" "$out/gaussians_scene_solid.ply"
  echo "DONE $c $(date +%H:%M:%S) $(cat $out/topo_continuity.json 2>/dev/null | tr -d '\n ' | cut -c1-160)"
done
echo ALL_DEMO50_DONE
