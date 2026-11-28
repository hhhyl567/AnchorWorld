"""SS-only 2x2 four-corner seed sweep through the REAL multidiff code path.

For each seed, build the 96^3 world (SS 24^3), 4 one-hot corner anchors, and run
sample_ss_world_multidiffusion (no SLAT/decode). Report each corner tile's
occupancy count and a two-shell score, to separate a systematic 2D-fusion
artifact from an unlucky seed-42 noise realization.
"""
from __future__ import annotations

import numpy as np
import torch

from core import _env  # noqa: F401
from core.anchor_encoder import encode_text_anchors_to_cache
from core.k_cond_sampler import stack_conds
from core.trellis_text import load_trellis_text_pipeline
from core.anchorworld.window_grid import build_overlapping_windows
from core.anchorworld.world_multidiffusion import sample_ss_world_multidiffusion
from scripts.diag_single_window import PROMPTS

torch.set_grad_enabled(False)


def tile_score(xyz, wx, wz):
    m = (xyz[:, 0] >= wx) & (xyz[:, 0] < wx + 64) & (xyz[:, 2] >= wz) & (xyz[:, 2] < wz + 64)
    y = xyz[m, 1].numpy()
    if len(y) < 50:
        return len(y), 0.0, 0.0
    shell = (((y >= 4) & (y < 16)) | ((y >= 44) & (y < 56))).sum()
    middle = ((y >= 24) & (y < 40)).sum()
    return len(y), shell / max(middle, 1), float(np.median(y))


def main():
    pipe = load_trellis_text_pipeline()
    entries = [
        {"id": "forest", "prompt": PROMPTS["forest"], "label": "forest"},
        {"id": "desert", "prompt": PROMPTS["desert"], "label": "desert"},
        {"id": "snow", "prompt": PROMPTS["snow"], "label": "snow"},
        {"id": "volcano", "prompt": PROMPTS["volcano"], "label": "volcano"},
    ]
    caches = encode_text_anchors_to_cache(
        pipeline=pipe, anchor_configs=entries, cache_dir="outputs/_diag_cache", seed=42
    )
    cond_dicts = [
        {"cond": caches[a]["cond"]["cond"].to(pipe.device),
         "neg_cond": caches[a]["cond"]["neg_cond"].to(pipe.device)}
        for a in ("forest", "desert", "snow", "volcano")
    ]
    merged = stack_conds(cond_dicts)

    world = (96, 64, 96)
    windows = build_overlapping_windows(world, 64, 0.5)
    # corner anchors at grid (0,0),(1,0),(0,1),(1,1) -> planar world units
    v2w = 1.0 / 64.0
    half = 31.5
    stride = 32
    planar = [
        (half * v2w, half * v2w),
        ((stride + half) * v2w, half * v2w),
        (half * v2w, (stride + half) * v2w),
        ((stride + half) * v2w, (stride + half) * v2w),
    ]
    anchor_pos = {"forest": (0, 0), "desert": (1, 0), "snow": (0, 1), "volcano": (1, 1)}
    ids = ["forest", "desert", "snow", "volcano"]
    sigma = 80.0 * v2w

    print(f"{'seed':>5} | {'forest(0,0)':>22} | {'desert(1,0)':>22} | {'snow(0,1)':>22} | {'volcano(1,1)':>22}")
    for seed in (42, 1, 7, 100, 2025, 99, 31337, 555):
        coords, _, _ = sample_ss_world_multidiffusion(
            pipe, merged, windows, world, planar, sigma,
            steps=25, cfg_strength=7.5, cfg_interval=(0.5, 1.0), rescale_t=3.0,
            voxel_to_world=v2w, seed=seed, verbose=False,
            one_hot_at_anchors=True, anchor_ids=ids, anchor_grid_positions=anchor_pos,
            cond_fusion="blend",
        )
        xyz = coords[:, 1:].cpu()
        cells = [
            tile_score(xyz, 0, 0), tile_score(xyz, 32, 0),
            tile_score(xyz, 0, 32), tile_score(xyz, 32, 32),
        ]
        msg = " | ".join(f"N={n:6d} shell={s:4.2f} med={m:3.0f}" for n, s, m in cells)
        print(f"{seed:>5} | {msg}")


if __name__ == "__main__":
    main()
