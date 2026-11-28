#!/usr/bin/env python3
"""v9 extrusion prototype: programmatic geometric union, model does appearance.

1. Start from the pure-forest single-window coords (env geometry + ground).
2. In map-band columns, fill voxels continuously from the column floor up to a
   tall wall top → a solid wall seated on the existing ground (no float, no white
   hole; junctions are a column union automatically).
3. On the SAME union coords run env SLAT and wall SLAT independently.
4. Per-voxel feats: wall where extruded, env elsewhere → ONE decode
   (logit_blend). The model supplies stone appearance only on the wall.

Renders top + oblique previews of the decoded PLY.
"""
from __future__ import annotations
import argparse
import gc
import sys
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

MAP = "assets/topology_maps/forest_window_crop.png"
ENV_COORDS = "outputs/probe_v9_wall_ss_mix/coords_base.pt"


def _argv():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall_top", type=int, default=48)
    ap.add_argument("--core_thresh", type=float, default=0.5)
    ap.add_argument("--half_width", type=float, default=3.5)
    ap.add_argument("--shoulder", type=float, default=2.0)
    return ap.parse_args()


def main():
    args = _argv()
    from core import _env  # noqa
    import torch
    import trellis.modules.sparse as sp
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_grid import (
        build_overlapping_windows, world_size_for_grid,
    )
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchorworld.world_multidiffusion import (
        sample_slat_world_multidiffusion,
    )
    from core.anchorworld.decode_logit_blend import (
        decode_slat_windows_logit_blend,
    )
    from core.topo_field import skeleton_distance_weights

    forest = (
        "A lush green forest and park landscape viewed straight down from above, "
        "dense green trees, grassy lawns, bushes and undergrowth, soft bright "
        "daylight, natural green woodland terrain, wide aerial terrain map, "
        "continuous canopy without circular clearings"
    )
    wall = (
        "A long continuous light gray stone and brick defensive wall seen from "
        "directly overhead, clean even light-gray stone blocks, flat bright "
        "sunlit wall top, a single connected fortified wall, aerial top-down "
        "view on flat ground"
    )

    pipe = load_trellis_text_pipeline(); dev = pipe.device
    world_vox = world_size_for_grid(1, 1, window_size=64, overlap_ratio=0.5)
    windows = build_overlapping_windows(world_vox, window_size=64, overlap_ratio=0.5)

    # ── 1. extrude geometry ────────────────────────────────────────────────
    env = torch.load(ENV_COORDS, weights_only=True).cpu().int()
    planar = env[:, 1:3].double() / 64.0
    wcol = skeleton_distance_weights(
        MAP, "black", planar.numpy(), extent=1.0,
        half_width=args.half_width, shoulder=args.shoulder)
    core_cols = {(int(r[1]), int(r[2])) for r, ww in zip(env.numpy(), wcol)
                 if ww > args.core_thresh}

    # group existing z per column
    col_z: dict = {}
    for r in env.numpy():
        col_z.setdefault((r[1], r[2]), []).append(int(r[3]))

    new_rows = []
    for (x, y) in core_cols:
        zs = col_z.get((x, y), [])
        zfloor = min(zs) if zs else 29
        for z in range(zfloor, args.wall_top + 1):
            if z not in zs:
                new_rows.append([0, x, y, z])
    new = torch.tensor(new_rows, dtype=torch.int32) if new_rows else torch.zeros(0, 4, dtype=torch.int32)
    n_env = env.shape[0]
    coords = torch.cat([env, new], dim=0).to(dev)
    is_new = torch.cat([torch.zeros(n_env, dtype=torch.bool),
                        torch.ones(new.shape[0], dtype=torch.bool)]).to(dev)
    print(f"[extrude] env N={n_env} new wall voxels={new.shape[0]} total={coords.shape[0]} "
          f"core cols={len(core_cols)} wall_top={args.wall_top}")

    # ── 2. two SLATs on the same union coords ──────────────────────────────
    def run_slat(prompt, seed_v):
        cd = pipe.get_cond([prompt])
        merged = stack_conds([{"cond": cd["cond"], "neg_cond": cd["neg_cond"]}])
        out = sample_slat_world_multidiffusion(
            pipe, merged, coords, windows,
            [[0.5, 0.5]], 0.5, steps=25, cfg_strength=7.5,
            cfg_interval=(0.5, 1.0), rescale_t=3.0, voxel_to_world=1 / 64,
            seed=seed_v, cond_fusion="blend", filament_guide=None)
        if not torch.equal(out.coords, coords):
            raise RuntimeError("SLAT reordered coords; need key-aligned merge")
        return out.feats

    feats_env = run_slat(forest, seed_v=43)
    feats_wall = run_slat(wall, seed_v=43)
    print("[slat] env + wall feats:", tuple(feats_env.shape))

    out_dir = Path("outputs/probe_v9_extrude"); out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"feats_env": feats_env.cpu(), "feats_wall": feats_wall.cpu(),
                "coords": coords.cpu(), "is_new": is_new.cpu()},
               out_dir / "slats.pt")

    def decode(feats, tag):
        slat = sp.SparseTensor(feats=feats, coords=coords)
        sub = out_dir / tag; sub.mkdir(exist_ok=True)
        ply = decode_slat_windows_logit_blend(
            pipe, slat, coords, windows, str(sub),
            tile_span=1.0, overlap_ratio=0.5, flip_y=True,
            world_voxel=tuple(world_vox), sigma_vox=16.0, emit_mode="overlap",
            kernel_sigma_local=0.03, min_opacity=0.01, opacity_mode="multiply")
        return ply

    # ── 3. decode variants ─────────────────────────────────────────────────
    feats_all = torch.where(is_new[:, None], feats_wall, feats_env)
    variants = {"all_dims": feats_all}
    plys = {tag: decode(f, tag) for tag, f in variants.items()}

    # ── 4. render top + oblique for each ───────────────────────────────────
    sys.path.insert(0, str(_ROOT / "scripts"))
    from render_tile_previews import render_ply
    for tag, ply in plys.items():
        render_ply(ply, str(out_dir / tag / "previews"), res=800,
                   views="top,oblique", kernel_size=0.1, world_y_up=True)


if __name__ == "__main__":
    main()
