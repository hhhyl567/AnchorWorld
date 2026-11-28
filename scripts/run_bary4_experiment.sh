#!/usr/bin/env bash
set -euo pipefail
cd /root/gpufree-data/StyleMorphWorld
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/opt/conda/envs/smw/bin/python
mkdir -p outputs/bary4_experiment
for tag in ot_l0 ot_l025 ot_l1 blend_current; do
    name="aw_bary4_${tag}_seed2025"
    out="outputs/$name"
    if [[ -e "$out" ]]; then
        echo "Output already exists: $out; refusing to overwrite" >&2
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
"$PY" scripts/eval_world.py \
    --run outputs/aw_bary4_blend_current_seed2025 \
    --run outputs/aw_bary4_ot_l0_seed2025 \
    --run outputs/aw_bary4_ot_l025_seed2025 \
    --run outputs/aw_bary4_ot_l1_seed2025 \
    --jsonl outputs/bary4_experiment/eval.jsonl
echo "COMPLETE $(date -Is)"
