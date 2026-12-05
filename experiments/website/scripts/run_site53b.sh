#!/bin/bash
cd /root/gpufree-data/StyleMorphWorld
PY=/opt/conda/envs/smw/bin/python
STAGE=/root/gpufree-data/orbit_mp4_new

"$PY" - << 'PY'
import json
FLOWERS = ("A long continuous flower bed seen from directly overhead, thousands of small individual blossoms in mixed "
           "patches of red, yellow, white, orange and purple with green leaves between them, low-growing flowers of even "
           "height close to the ground, a single connected band with gentle curves, aerial top-down view on flat ground")
for name, guide in (("flowers2_serpentine", None), ("loop_flowers", "assets/topology_maps/meander_loop_v1.png")):
    cfg = json.load(open("configs/demo48_carpet_serpentine.json"))
    cfg["name"] = f"site53_{name}"
    if guide:
        cfg["filaments"]["image"] = guide
    c = cfg["filaments"]["classes"][0]
    c["name"], c["prompt"] = "flowers", FLOWERS
    json.dump(cfg, open(f"configs/site53_{name}.json", "w"), indent=2, ensure_ascii=False)
    print("CFG", name, flush=True)
PY

D=/root/gpufree-data/StyleMorphWorld_Integrated/outputs/demo51_flowers_height_regularized_serpentine_seed42
"$PY" -u /tmp/flatten_band_height.py "$D" --ply gaussians_scene.ply --out gaussians_scene_flat_site.ply &&
  OUT_DIR="$STAGE" PLY_NAME=gaussians_scene_flat_site.ply "$PY" -u /tmp/render_orbit_mp4.py "site53_flowers_integrated=$D" &&
  echo "MP4_OK flowers_integrated"
rm -f "$D/gaussians_scene_flat_site.ply"

while ! grep -q ALL_SITE53_DONE /tmp/run_site53.log; do sleep 60; done
sed -i 's/^for c in .*; do$/for c in flowers2_serpentine; do/' /tmp/run_site53.sh
bash /tmp/run_site53.sh > /tmp/run_site53c.log 2>&1
echo ALL_SITE53B_DONE
