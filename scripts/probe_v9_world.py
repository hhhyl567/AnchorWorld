#!/usr/bin/env python3
"""v9 world deployment: extrude wall geometry over the full 5x5 map, per-source
SLAT, single decode. Reuses the official env run's OT conds so anchor/window
fusion matches the baseline exactly.

1. env coords (env run cache) → in map-band columns, fill voxels from the column
   floor up to ``wall_top`` → solid wall seated on existing ground.
2. Re-run env SLAT + wall SLAT on the SAME union coords (env SLAT uses the env
   run's per-window OT conds; wall SLAT uses the wall cond for every window).
3. Per-voxel feats: wall where extruded, env elsewhere → ONE decode
   (logit_blend + coverage). Renders top + oblique.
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

ENV_RUN = "outputs/anchorworld_5x5_v9_env_base"
MAP = "assets/topology_maps/random_road_map_rot180.png"


def _argv():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall_top", type=int, default=48)
    ap.add_argument("--core_thresh", type=float, default=0.5)
    ap.add_argument("--half_width", type=float, default=3.5)
    ap.add_argument("--shoulder", type=float, default=2.0)
    ap.add_argument("--out", default="outputs/probe_v9_world")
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

    wall = (
        "A long continuous light gray stone and brick defensive wall seen from "
        "directly overhead, clean even light-gray stone blocks, flat bright "
        "sunlit wall top, a single connected fortified wall, aerial top-down "
        "view on flat ground"
    )

    pipe = load_trellis_text_pipeline(); dev = pipe.device
    world_vox = world_size_for_grid(5, 5, window_size=64, overlap_ratio=0.5)
    windows = build_overlapping_windows(world_vox, window_size=64, overlap_ratio=0.5)
    extent = max(max(w.end[0] for w in windows), max(w.end[1] for w in windows)) / 64.0

    # ── 1. extrude geometry over the full map ──────────────────────────────
    env = torch.load(f"{ENV_RUN}/cache/world_coords.pt", weights_only=True).cpu().int()
    planar = env[:, 1:3].double() / 64.0
    wcol = skeleton_distance_weights(
        MAP, "black", planar.numpy(), extent=extent,
        half_width=args.half_width, shoulder=args.shoulder)
    core_cols = {(int(r[1]), int(r[2])) for r, ww in zip(env.numpy(), wcol)
                 if ww > args.core_thresh}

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
          f"core cols={len(core_cols)} wall_top={args.wall_top} extent={extent:.3f}")

    # ── 2. env SLAT (env run OT conds) + wall SLAT on union coords ─────────
    ot_dir = Path(ENV_RUN) / "cache" / "ot_conds_slat"
    ot_env = [torch.load(ot_dir / f"win_{wi}.pt", weights_only=True).to(dev)
              for wi in range(len(windows))]
    # merged cond: 2 anchors (city, forest) in the same order as the env run
    cond_dir = Path(ENV_RUN) / "cache"
    city_d = torch.load(cond_dir / "day_city" / "cond.pt", weights_only=True)
    forest_d = torch.load(cond_dir / "forest_green" / "cond.pt", weights_only=True)
    city_c = city_d["cond"].to(dev)
    forest_c = forest_d["cond"].to(dev)
    merged_env = stack_conds([
        {"cond": city_c, "neg_cond": city_c},
        {"cond": forest_c, "neg_cond": forest_c},
    ])

    anchors_planar = [[0.0, 0.0], [4.0, 4.0]]  # city[0,0], forest[4,4]

    def run_slat(merged, ot, seed_v):
        out = sample_slat_world_multidiffusion(
            pipe, merged, coords, windows, anchors_planar, 1.25,
            steps=25, cfg_strength=7.5, cfg_interval=(0.5, 1.0),
            rescale_t=3.0, voxel_to_world=1 / 64, seed=seed_v,
            cond_fusion="ot", window_ot_conds=ot,
            one_hot_at_anchors=True, filament_guide=None)
        if not torch.equal(out.coords, coords):
            raise RuntimeError("SLAT reordered coords; need key-aligned merge")
        return out.feats

    feats_env = run_slat(merged_env, ot_env, seed_v=43)
    cd = pipe.get_cond([wall])
    merged_wall = stack_conds([{"cond": cd["cond"], "neg_cond": cd["neg_cond"]}] * 2)
    ot_wall = [cd["cond"].to(dev) for _ in windows]
    feats_wall = run_slat(merged_wall, ot_wall, seed_v=43)
    print("[slat] env + wall feats:", tuple(feats_env.shape))

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"feats_env": feats_env.cpu(), "feats_wall": feats_wall.cpu(),
                "coords": coords.cpu(), "is_new": is_new.cpu()},
               out_dir / "slats.pt")

    # ── 3. per-voxel source feats, single decode ───────────────────────────
    feats = torch.where(is_new[:, None], feats_wall, feats_env)
    slat = sp.SparseTensor(feats=feats, coords=coords)
    scene_ply = decode_slat_windows_logit_blend(
        pipe, slat, coords, windows, str(out_dir),
        tile_span=1.0, overlap_ratio=0.5, flip_y=True,
        world_voxel=tuple(world_vox), sigma_vox=16.0, emit_mode="overlap",
        kernel_sigma_local=0.1, min_opacity=0.01, opacity_mode="coverage")
    print("[decode]", scene_ply)

    # ── 4. render top + oblique ────────────────────────────────────────────
    sys.path.insert(0, str(_ROOT / "scripts"))
    from render_tile_previews import render_ply
    render_ply(scene_ply, str(out_dir / "previews"), res=1000,
               views="top,oblique", kernel_size=0.1, world_y_up=True)


if __name__ == "__main__":
    main()
