#!/usr/bin/env python3
"""RePaint 硬约束基底探针（v9 续）：概念供体 SS 每步把带区 latent 覆盖为
基底前向加噪态，判决"已知为占"硬约束能否把生长钉在带上。

判决指标（与 SDEdit 上轮一致）：带内生长柱覆盖（基线 ~40%，门槛 ≥60%）、
生长柱带内占比（基线 ~0.34，门槛 >0.5）。扫 2 板厚 × 2 种子。

用法：
    python scripts/probe_repaint_slab.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SS_ENC = "/root/gpufree-data/models/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"


def main():
    from core import _env  # noqa
    import torch
    import torch.nn.functional as F
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_morph import build_window_plan
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchorworld.world_multidiffusion import sample_ss_world_multidiffusion
    from core.topo_field import skeleton_distance_weights
    from core.topo_compose import band_growth_coverage, band_slab_occupancy, grown_column_grid

    pipeline = load_trellis_text_pipeline()
    dev = pipeline.device
    from trellis.models import from_pretrained

    enc = from_pretrained(SS_ENC).to(dev).eval()

    gx, gy = np.meshgrid(np.arange(192), np.arange(192), indexing="ij")
    planar = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64) / 64.0
    w_grid = skeleton_distance_weights(
        "assets/topology_maps/random_road_map_rot180.png", "black", planar,
        extent=3.0, flip_y=True, half_width=3.5, shoulder=2.0,
    ).reshape(192, 192)
    band = w_grid > 0.5

    wall_prompt = (
        "A long continuous ancient city defensive wall seen from directly overhead, "
        "tall weathered gray stone and brick wall with crenellated battlements, a single "
        "connected fortified wall with occasional guard towers, aerial top-down view on flat ground"
    )
    cc = pipeline.get_cond([wall_prompt])
    _, wins = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    r_merged = stack_conds(
        [{"cond": cc["cond"].to(dev), "neg_cond": cc["neg_cond"].to(dev)}] * 2
    )
    r_ot = [cc["cond"].to(dev)] * len(wins)

    def w_of(cd):
        p = cd[:, 1:3].double().cpu().numpy() / 64.0
        return skeleton_distance_weights(
            "assets/topology_maps/random_road_map_rot180.png", "black", p,
            extent=3.0, flip_y=True, half_width=3.5, shoulder=2.0,
        )

    for thick in (4, 8):
        slab = band_slab_occupancy(w_grid, z_lo=26, z_hi=26 + thick)
        with torch.no_grad():
            occ_in = torch.as_tensor(slab, device=dev, dtype=torch.float32)[None, None]
            z_slab = enc(occ_in)
            # 掩码：dense 板占用 max-pool 下采样到 latent 48²×16
            mask = (
                F.max_pool3d(occ_in, kernel_size=4, stride=4) > 0.5
            )  # [1,1,48,48,16]
        print(f"[probe] thick={thick}: slab {int(slab.sum())} vox, mask cells {int(mask.sum())}")
        for seed in (42, 1042):
            coords, vox, zs = sample_ss_world_multidiffusion(
                pipeline, r_merged, wins, (192, 192, 64),
                [[0.0, 0.0], [3.0, 3.0]], 1.25, steps=25, cfg_strength=7.5,
                cfg_interval=(0.5, 0.95), rescale_t=3.0, voxel_to_world=1 / 64,
                seed=seed, cond_fusion="ot", window_ot_conds=r_ot,
                filament_guide=None,
                sdedit={"mode": "repaint", "z_init": z_slab, "mask": mask, "t_start": 1.0},
            )
            cdn = coords.cpu().numpy()
            m = band_growth_coverage(
                cdn, w_of(coords), grid_shape=(192, 192),
                ground_pct=15.0, smooth_k=5, min_growth=4.0,
            )
            grown = grown_column_grid(cdn, (192, 192), ground_pct=15.0, smooth_k=5, min_growth=4.0)
            share = float((grown & band).sum() / max(int(grown.sum()), 1))
            torch.save(coords.cpu(), f"outputs/probe_repaint_t{thick}_s{seed}_coords.pt")
            print(
                f"[probe] thick={thick} seed={seed}: N={coords.shape[0]} "
                f"带内生长覆盖={m['coverage']:.3f} 生长柱带内占比={share:.3f} "
                f"生长柱总数={int(grown.sum())}（板外生长={int((grown & ~band).sum())}）"
            )
            del vox, zs
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
