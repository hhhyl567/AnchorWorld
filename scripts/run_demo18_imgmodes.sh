#!/bin/bash
# demo18a/b/c: image_mode cls / norm / mix 三连跑 + ringfix + 渲染
set -u
cd /root/gpufree-data/StyleMorphWorld
export PYTHONPATH=. HF_ENDPOINT=https://hf-mirror.com PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/opt/conda/envs/smw/bin/python

for v in demo18a_river_imgcls demo18b_river_imgnorm demo18c_river_imgmix; do
  out=outputs/${v}_seed42
  echo "=== $v: world gen ==="
  $PY -m pipeline.build_anchorworld configs/${v}.json "$out" --seed 42 \
    > outputs/${v}.log 2>&1
  rc=$?
  echo "=== $v: gen rc=$rc ==="
  [ $rc -ne 0 ] && continue
  echo "=== $v: ringfix ==="
  $PY scripts/repair_band_ring.py "$out" >> outputs/${v}.log 2>&1
  echo "=== $v: render ==="
  $PY scripts/render_tile_previews.py -p "$out/gaussians_scene_ringfix.ply" \
    -o "$out/previews_ringfix" >> outputs/${v}.log 2>&1
  echo "=== $v: done ==="
done
echo "ALL DONE"
