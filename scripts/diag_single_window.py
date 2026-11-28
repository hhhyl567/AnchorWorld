"""Diagnostic: native TRELLIS-text single-window baseline.

Runs the stock pipeline (no AnchorWorld fusion) for one prompt and reports:
  - SS occupancy: global y histogram, per-planar-column internal y gaps
  - Gaussian output: y histogram (in [-0.5, 0.5] local frame)

Purpose: decide whether the "two stacked shells" artifact at 6x6 already
exists in a single native TRELLIS tile, or is introduced by shared-world
Multidiffusion / decode placement.

Usage:
    python scripts/diag_single_window.py --prompt forest --out outputs/diag_native_forest
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from core import _env  # noqa: F401
from core.anchor_encoder import encode_text_anchors_to_cache
from core.trellis_text import load_trellis_text_pipeline

PROMPTS = {
    "forest": "A lush green forest landscape with dense pine trees, mossy rocks, ferns and undergrowth, soft dappled sunlight, natural woodland terrain",
    "desert": "A sandy desert landscape with orange dunes, rocky mesas, scattered cacti, dry cracked earth, warm arid atmosphere, natural desert terrain",
    "snow": "A natural snow-covered alpine mountain landscape with icy peaks, glacier ridges, white powder slopes, exposed grey rock, cold crisp winter atmosphere, wide outdoor terrain",
    "volcano": "A natural volcanic landscape with a steaming crater, dark basalt rock, ash-covered slopes, sparse dry vegetation at the foothills, warm sunset light, wide outdoor terrain",
}


def ss_y_report(coords_xyz: np.ndarray, label: str) -> None:
    y = coords_xyz[:, 1]
    x, z = coords_xyz[:, 0], coords_xyz[:, 2]
    print(f"[{label}] SS N={len(y)} y range [{y.min()},{y.max()}]")
    hist, edges = np.histogram(y, bins=np.arange(0, 65, 4))
    tops = sorted(range(len(hist)), key=lambda i: -hist[i])[:3]
    print("  top y-bins:", [(int(edges[i]), int(hist[i])) for i in tops])
    # per-column gaps
    key = x.astype(np.int64) * 100000 + z.astype(np.int64)
    order = np.argsort(key)
    ks, ys = key[order], y[order]
    uniq, starts = np.unique(ks, return_index=True)
    gaps = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(ks)
        yy = np.unique(ys[s:e])
        if len(yy) >= 2:
            gaps.append(int(np.diff(yy).max()))
    gaps = np.asarray(gaps)
    if len(gaps):
        for t in (8, 12, 16, 24):
            print(f"  columns with internal y-gap>={t}: {(gaps >= t).mean() * 100:.1f}%")


def gauss_y_report(ply_path: str, label: str) -> None:
    from plyfile import PlyData

    v = PlyData.read(ply_path)["vertex"].data
    y = np.asarray(v["y"])
    hist, edges = np.histogram(y, bins=16, range=(-0.5, 0.5))
    hmax = max(hist.max(), 1)
    print(f"[{label}] Gauss N={len(y)} y[{y.min():+.3f},{y.max():+.3f}]")
    print("  " + " ".join(f"{h / hmax:.2f}" for h in hist))
    lo = hist[:8].sum()
    hi = hist[8:].sum()
    print(f"  mass lower-half(y<-0.03)={lo / (lo + hi) * 100:.1f}%  upper-half={hi / (lo + hi) * 100:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="forest", choices=sorted(PROMPTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--cfg", type=float, default=7.5)
    ap.add_argument("--cfg_hi", type=float, default=0.95)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    pipeline = load_trellis_text_pipeline()
    prompt = PROMPTS[args.prompt]

    # ---- 1) stock native run (pipeline.run: its own sampler + CFG) ----------
    torch.manual_seed(args.seed)
    params = {"steps": args.steps, "cfg_strength": args.cfg}
    native_ply = os.path.join(args.out, "native.ply")
    native_coords = os.path.join(args.out, "native_coords.pt")
    if not (os.path.exists(native_ply) and os.path.exists(native_coords)):
        out = pipeline.run(
            prompt,
            seed=args.seed,
            sparse_structure_sampler_params=params,
            slat_sampler_params=params,
            formats=["gaussian"],
        )
        g = out["gaussian"][0] if isinstance(out["gaussian"], list) else out["gaussian"]
        g.save_ply(native_ply)

        # occupancy from a fresh SS sample for stats
        cond = pipeline.get_cond([prompt])
        torch.manual_seed(args.seed)
        coords = pipeline.sample_sparse_structure(cond, 1, sampler_params=params)
        torch.save(coords.cpu(), os.path.join(args.out, "native_coords.pt"))
    coords = torch.load(os.path.join(args.out, "native_coords.pt"), weights_only=True)
    ss_y_report(coords[:, 1:].numpy(), "native-SS")
    gauss_y_report(native_ply, "native-Gauss")

    # ---- 2) AnchorWorld single-window (1x1 grid) through Eq.2-4 code --------
    from core.anchorworld.window_grid import build_overlapping_windows
    from core.anchorworld.window_morph import anchors_to_planar_world
    from core.anchorworld.world_multidiffusion import run_strict_anchorworld

    anchor_entries = [{"id": args.prompt, "prompt": prompt, "label": args.prompt}]
    os.makedirs(os.path.join(args.out, "cache"), exist_ok=True)
    anchor_caches = encode_text_anchors_to_cache(
        pipeline=pipeline,
        anchor_configs=anchor_entries,
        cache_dir=os.path.join(args.out, "cache"),
        seed=args.seed,
        run_solo=False,
    )
    windows = build_overlapping_windows((64, 64, 64), window_size=64, overlap_ratio=0.5)
    anchor_ids, planar = anchors_to_planar_world(
        {args.prompt: (0, 0)}, window_size=64, overlap_ratio=0.5, voxel_to_world=1.0 / 64.0
    )
    morph = {
        "sparse_structure_steps": args.steps,
        "slat_steps": args.steps,
        "cfg_strength": args.cfg,
        "cfg_interval": [0.5, args.cfg_hi],
        "rescale_t": 3.0,
        "one_hot_at_anchors": True,
        "cond_fusion": "blend",
        "decode_mode": "voronoi",
    }
    aw_out = os.path.join(args.out, f"aw1x1_cfg{args.cfg_hi}")
    os.makedirs(os.path.join(aw_out, "cache"), exist_ok=True)
    scene = run_strict_anchorworld(
        pipeline=pipeline,
        anchor_caches=anchor_caches,
        anchor_ids=anchor_ids,
        anchors_planar=planar,
        windows=windows,
        world_voxel=(64, 64, 64),
        out_dir=aw_out,
        sigma=80.0 / 64.0,  # planar units (voxel_to_world=1/64)
        morphing_params=morph,
        seed=args.seed,
        voxel_to_world=1.0 / 64.0,
        tile_span=1.0,
        overlap_ratio=0.5,
        flip_y=True,
        anchor_grid_positions={args.prompt: (0, 0)},
    )
    coords2 = torch.load(os.path.join(aw_out, "cache", "world_coords.pt"), weights_only=True)
    ss_y_report(coords2[:, 1:].numpy(), "aw1x1-SS")
    gauss_y_report(scene, "aw1x1-Gauss(flip_y)")
    print("native ply:", native_ply)
    print("aw scene:", scene)


if __name__ == "__main__":
    main()
