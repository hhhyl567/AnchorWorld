#!/usr/bin/env python3
"""Probe: batch 上下文是否改变单 seed 的概念 SS 终局（lookahead 误杀归因）。

ladder K=3 → 粒子 0/1/2 的初始噪声分别等于锦标赛 try0/1/2（seed 1042/8961/16880）。
无重采样跑全程，对比 batch 内终局得分与锦标赛 solo 得分（0.339/0.270/0.409）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main():
    from core import _env  # noqa
    import torch
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_morph import build_window_plan
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchorworld.world_multidiffusion import sample_ss_world_multidiffusion
    from core.topo_field import skeleton_distance_weights

    wall_prompt = (
        "A long continuous ancient city defensive wall seen from directly overhead, "
        "tall weathered gray stone and brick wall with crenellated battlements, a single "
        "connected fortified wall with occasional guard towers, aerial top-down view on flat ground"
    )
    pipeline = load_trellis_text_pipeline()
    dev = pipeline.device
    _, wins = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    cc = pipeline.get_cond([wall_prompt])["cond"].to(dev)
    merged = stack_conds([{"cond": cc, "neg_cond": cc} for _ in range(2)])

    gx, gy = np.meshgrid(np.arange(192), np.arange(192), indexing="ij")
    planar = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64) / 64.0
    w_grid = skeleton_distance_weights(
        "assets/topology_maps/random_road_map_rot180.png", "black", planar,
        extent=3.0, flip_y=True, half_width=3.5, shoulder=2.0,
    ).reshape(192, 192)

    smc = {
        "particles": 3,
        "seed_ladder": True,       # seeds 1042, 8961, 16880 = 锦标赛 try0/1/2 的噪声
        "resample_fracs": [1.5],   # 超出步数范围 → 中间无重采样
        "beta": 1.0,
        "planar_weights": w_grid,
        "ground_pct": 15.0,
        "smooth_k": 5,
        "min_growth": 4.0,
    }
    coords, vox, zs = sample_ss_world_multidiffusion(
        pipeline, merged, wins, (192, 192, 64),
        [[0.0, 0.0], [3.0, 3.0]], 1.25, steps=25, cfg_strength=7.5,
        cfg_interval=(0.5, 0.95), rescale_t=3.0, voxel_to_world=1 / 64, seed=1042,
        cond_fusion="ot", window_ot_conds=[cc for _ in wins],
        filament_guide=None, smc=smc,
    )
    print("kept coords:", coords.shape[0])


if __name__ == "__main__":
    main()
