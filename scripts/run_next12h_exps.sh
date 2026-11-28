#!/usr/bin/env bash
# Next-round experiments after multi-seed verify. Run from repo root.
set -euo pipefail
cd /root/gpufree-data/StyleMorphWorld
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/opt/conda/envs/smw/bin/python

run() {
  local cfg="$1" seed="$2" out="$3" log="$4"
  echo "===== START $(date -Is) $out =====" | tee "$log"
  "$PY" -m pipeline.build_anchorworld --config "$cfg" --seed "$seed" --out "$out" 2>&1 | tee -a "$log"
  "$PY" scripts/render_tile_previews.py --ply "$out/gaussians_scene.ply" --out "$out/previews" \
    --res 800 --world_y_up --views top,side,oblique 2>&1 | tee -a "$log"
  "$PY" scripts/eval_world.py --run "$out" 2>&1 | tee -a "$log"
  echo "===== DONE $(date -Is) $out =====" | tee -a "$log"
}

# 1) SS ground-plane (no thin_ground) — desert + four
run configs/anchorworld_5x5_diagonal_daycity_desert_ot_gp.json 42 \
  outputs/aw_daycity_desert_gp_seed42 outputs/aw_exp_desert_gp.log
run configs/anchorworld_5x5_four_corners_daycity_desert_forest_village_blend_gp.json 42 \
  outputs/aw_daycity_four_gp_seed42 outputs/aw_exp_four_gp.log

# 2) Mid semantic pin + CFG10 control
run configs/anchorworld_5x5_four_corners_daycity_mid_blend.json 42 \
  outputs/aw_daycity_four_mid_seed42 outputs/aw_exp_four_mid.log
run configs/anchorworld_5x5_four_corners_daycity_cfg10_blend.json 42 \
  outputs/aw_daycity_four_cfg10_seed42 outputs/aw_exp_four_cfg10.log

# 3) Snow textured prompt
run configs/anchorworld_5x5_diagonal_daycity_snow_ot_tex.json 42 \
  outputs/aw_daycity_snow_tex_seed42 outputs/aw_exp_snow_tex.log

# Combined eval table
"$PY" scripts/eval_world.py \
  --run outputs/aw_daycity_desert_thin_v3_seed42 \
  --run outputs/aw_daycity_desert_gp_seed42 \
  --run outputs/aw_daycity_four_thin_seed42 \
  --run outputs/aw_daycity_four_gp_seed42 \
  --run outputs/aw_daycity_four_mid_seed42 \
  --run outputs/aw_daycity_four_cfg10_seed42 \
  --run outputs/aw_daycity_snow_thin_seed42 \
  --run outputs/aw_daycity_snow_tex_seed42 \
  --jsonl outputs/eval_next12h.jsonl 2>&1 | tee outputs/eval_next12h.log

echo ALL_NEXT_DONE
