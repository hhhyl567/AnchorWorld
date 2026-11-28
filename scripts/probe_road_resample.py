#!/usr/bin/env python3
"""Decisive v7 probe: does pure ROAD re-sampling on env coords paint a road?

Take one window's env coords, re-sample SLAT from fresh noise for 25 steps
under the road prompt only (K=1 → every window purely road), then decode and
render top. Compare against the environment world decoded from the same coords.

Geometry is identical (same coords), so this isolates the one open question:
inside its own prompt basin, does the model commit the ground to a visible road?
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

ROAD_PROMPT = (
    "A long continuous paved asphalt road seen from directly overhead, "
    "flat smooth gray road surface, a single connected road path with gentle "
    "curves, aerial top-down view on flat ground"
)


def main() -> None:
    from core import _env  # noqa: F401
    import trellis.modules.sparse as sp
    from core.trellis_text import load_trellis_text_pipeline
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_grid import build_overlapping_windows
    from core.anchorworld.window_morph import build_window_plan
    from scripts.render_tile_previews import render_ply

    pipe = load_trellis_text_pipeline()
    dev = pipe.device

    coords = torch.load(
        "outputs/anchorworld_5x5_diagonal_daycity_forest_ot_logitblend_seed42/cache/world_coords.pt",
        weights_only=True,
    ).to(dev).int()
    print(f"[probe] world coords N={coords.shape[0]}")

    # Real 5x5 overlapping windows (the actual plan used to produce the coords).
    world, windows = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    print(f"[probe] windows={len(windows)}")

    road = pipe.get_cond([ROAD_PROMPT])
    merged = stack_conds(
        [{"cond": road["cond"].to(dev), "neg_cond": road["neg_cond"].to(dev)}]
    )

    # Re-sample SLAT purely under the road prompt (cond_fusion blend, K=1).
    from core.anchorworld.world_multidiffusion import sample_slat_world_multidiffusion

    slat = sample_slat_world_multidiffusion(
        pipe,
        merged,
        coords,
        windows,
        anchors_planar=[(0.0, 0.0)],
        sigma_planar=0.0,
        steps=25,
        cfg_strength=7.5,
        cfg_interval=(0.5, 1.0),
        rescale_t=3.0,
        seed=43,
        cond_fusion="blend",
        verbose=True,
    )

    outdir = Path("outputs/probe_road_resample"); outdir.mkdir(parents=True, exist_ok=True)
    ply_path = outdir / "road.ply"
    gauss = pipe.decode_slat(
        sp.SparseTensor(feats=slat.feats, coords=slat.coords), ["gaussian"]
    )["gaussian"]
    if isinstance(gauss, list):
        gauss = gauss[0]
    gauss.save_ply(str(ply_path))
    render_ply(str(ply_path), str(outdir / "prev"), res=500, views="top,oblique", world_y_up=True)
    print(f"[probe] → {outdir}")


if __name__ == "__main__":
    main()
