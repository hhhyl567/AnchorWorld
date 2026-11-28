#!/usr/bin/env bash
# Conflict-aware velocity blend vs saved no-schedule static blend. No overwrites.
set -euo pipefail
cd /root/gpufree-data/StyleMorphWorld
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/opt/conda/envs/smw/bin/python
mkdir -p outputs/bary4_experiment
for tag in blend_conflict blend_conflict_late; do
    name="aw_bary4_${tag}_seed2025"
    out="outputs/$name"
    if [[ -e "$out" ]]; then
        echo "Output exists; refusing to overwrite: $out" >&2
        exit 1
    fi
    echo "START $name $(date -Is)"
    "$PY" -u -m pipeline.build_anchorworld --config "configs/$name.json" \
        --seed 2025 --out "$out" > "outputs/bary4_experiment/$tag.log" 2>&1
    "$PY" scripts/render_tile_previews.py --ply "$out/gaussians_scene.ply" \
        --out "$out/previews" --world_y_up True --views top,oblique,side \
        >> "outputs/bary4_experiment/$tag.log" 2>&1
    "$PY" scripts/eval_world.py --run "$out" --jsonl "outputs/bary4_experiment/${tag}_eval.jsonl" \
        >> "outputs/bary4_experiment/$tag.log" 2>&1
    echo "DONE $name $(date -Is)"
done
printf 'SUCCESS\n' > outputs/bary4_experiment/conflict_blend.status
