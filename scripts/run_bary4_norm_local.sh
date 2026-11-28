#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/StyleMorphWorld
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/opt/conda/envs/smw/bin/python
for tag in ot_norm_local_v2 linear_norm_local_v2; do
 name="aw_bary4_${tag}_seed2025"
 out="outputs/$name"
 if [[ -e "$out" ]]; then echo "Refusing overwrite: $out"; exit 1; fi
 "$PY" -u -m pipeline.build_anchorworld --config "configs/$name.json" --seed 2025 --out "$out" > "outputs/bary4_experiment/norm_restore/$tag.log" 2>&1
 "$PY" scripts/render_tile_previews.py --ply "$out/gaussians_scene.ply" --out "$out/previews" --world_y_up True --views top,oblique,side >> "outputs/bary4_experiment/norm_restore/$tag.log" 2>&1
 "$PY" scripts/eval_world.py --run "$out" --jsonl "outputs/bary4_experiment/norm_restore/${tag}_eval.jsonl" >> "outputs/bary4_experiment/norm_restore/$tag.log" 2>&1
done
echo SUCCESS > outputs/bary4_experiment/norm_restore/status_local
