#!/usr/bin/env python3
"""Probe: pure wall prompt at SS — does the band get tall/thick voxels?"""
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

    wall_prompt = ("A long continuous ancient city defensive wall seen from directly overhead, "
                   "tall weathered gray stone and brick wall with crenellated battlements, a single "
                   "connected fortified wall with occasional guard towers, aerial top-down view on flat ground")
    pipeline = load_trellis_text_pipeline(); dev = pipeline.device
    _, wins = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    cc = pipeline.get_cond([wall_prompt])["cond"].to(dev)
    merged = stack_conds([{"cond": cc, "neg_cond": cc} for _ in range(2)])
    coords, vox, zs = sample_ss_world_multidiffusion(
        pipeline, merged, wins, (192, 192, 64),
        [[0.0, 0.0], [3.0, 3.0]], 1.25, steps=25, cfg_strength=7.5,
        cfg_interval=(0.5, 0.95), rescale_t=3.0, voxel_to_world=1 / 64, seed=42,
        cond_fusion="ot", window_ot_conds=[cc for _ in wins], filament_guide=None)
    torch.save(coords, "outputs/probe_wall_ss_coords.pt")
    print("wall SS total coords:", coords.shape[0])

    coords = coords.cpu()
    planar = coords[:, 1:3].double() / 64.0
    w = torch.as_tensor(skeleton_distance_weights(
        "assets/topology_maps/random_road_map_rot180.png", "black", planar.numpy(),
        extent=3.0, half_width=3.5, shoulder=2.0))
    z = coords[:, 3].cpu().numpy()
    for nm, sel in [("band", w > 0.5), ("offband", w <= 0.5)]:
        zz = z[sel.numpy()]
        print(f"{nm:8s} n={int(sel.sum()):6d} z min={zz.min()} mean={zz.mean():.1f} "
              f"p90={np.percentile(zz,90):.1f} max={zz.max()}")


if __name__ == "__main__":
    main()
