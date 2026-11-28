"""SS-only seed sweep: how THICK is the generated slab for flat prompts in 2D?

For each seed run the real 4-window 2x2 multidiff (all anchors = same flat
desert prompt, so no semantic conflict) and measure, over planar columns:
  thin  : vertical span <16 vox  (single-surface ground sheet)
  thick : vertical span >40 vox  (top + bottom closure separate -> "2 layers")
Also overall y p10/p50/p90. Tells whether flat prompts reliably give a thin
single sheet or whether seed selection / a height constraint is needed.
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

torch.set_grad_enabled(False)

DESERT_FLAT = open("assets/anchor/prompts/desert_flat.txt").read()
DESERT_FLAT = [l.strip() for l in DESERT_FLAT.splitlines() if l.strip() and not l.startswith("#")][0]


def main():
    pipe = load_trellis_text_pipeline()
    ids = ["a", "b", "c", "d"]
    entries = [{"id": i, "prompt": DESERT_FLAT, "label": "desert_flat"} for i in ids]
    caches = encode_text_anchors_to_cache(
        pipeline=pipe, anchor_configs=entries, cache_dir="outputs/_diag_cache", seed=42
    )
    merged = stack_conds(
        [{"cond": caches[i]["cond"]["cond"].to(pipe.device),
          "neg_cond": caches[i]["cond"]["neg_cond"].to(pipe.device)} for i in ids]
    )
    world = (96, 64, 96)
    windows = build_overlapping_windows(world, 64, 0.5)
    v2w = 1.0 / 64.0
    half, stride = 31.5, 32
    planar = [
        (half * v2w, half * v2w), ((stride + half) * v2w, half * v2w),
        (half * v2w, (stride + half) * v2w), ((stride + half) * v2w, (stride + half) * v2w),
    ]
    pos = {"a": (0, 0), "b": (1, 0), "c": (0, 1), "d": (1, 1)}
    sigma = 80.0 * v2w
    print(f"{'seed':>6} {'N':>6} {'p10':>4}{'p50':>4}{'p90':>4} | thin% thick% | col-gap>=12%")
    for seed in (42, 1, 7, 100, 2025, 99):
        coords, _, _ = sample_ss_world_multidiffusion(
            pipe, merged, windows, world, planar, sigma, steps=25, cfg_strength=7.5,
            cfg_interval=(0.5, 0.95), rescale_t=3.0, voxel_to_world=v2w, seed=seed,
            verbose=False, one_hot_at_anchors=True, anchor_ids=ids,
            anchor_grid_positions=pos, cond_fusion="blend",
        )
        c = coords[:, 1:].cpu().numpy()
        x, y, z = c[:, 0], c[:, 1], c[:, 2]
        key = x.astype(np.int64) * 100000 + z.astype(np.int64)
        order = np.argsort(key)
        ks, ys = key[order], y[order]
        _, starts = np.unique(ks, return_index=True)
        spans, gaps = [], []
        for j, s in enumerate(starts):
            e = starts[j + 1] if j + 1 < len(starts) else len(ks)
            u = np.unique(ys[s:e])
            spans.append(u.max() - u.min())
            if len(u) > 1:
                gaps.append(np.diff(u).max())
        spans = np.asarray(spans); gaps = np.asarray(gaps)
        print(f"{seed:>6} {len(y):>6} {np.percentile(y,10):>4.0f}{np.percentile(y,50):>4.0f}{np.percentile(y,90):>4.0f} | "
              f"{(spans<16).mean()*100:4.0f} {(spans>40).mean()*100:4.0f} | {(gaps>=12).mean()*100:5.1f}")


if __name__ == "__main__":
    main()
