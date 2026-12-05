#!/bin/bash
cd /root/gpufree-data/StyleMorphWorld
PY=/opt/conda/envs/smw/bin/python
"$PY" - << 'PY'
import json
cfg = json.load(open("configs/color52_sakura.json"))
cfg["name"] = "site53_loop_sakura"
cfg["filaments"]["image"] = "assets/topology_maps/meander_loop_v1.png"
cfg["filaments"]["geo"]["env_coords_cache"] = "outputs/color52_sakura_seed42/cache/world_coords_env.pt"
json.dump(cfg, open("configs/site53_loop_sakura.json", "w"), indent=2, ensure_ascii=False)
print("CFG loop_sakura", flush=True)
PY
while ! grep -q ALL_SITE53B_DONE /tmp/run_site53b.log; do sleep 60; done
sed -i 's/^for c in .*; do$/for c in loop_sakura; do/' /tmp/run_site53.sh
bash /tmp/run_site53.sh > /tmp/run_site53d_inner.log 2>&1
echo ALL_SITE53D_DONE
