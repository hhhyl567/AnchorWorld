#!/usr/bin/env python3
"""v9 concept-agnostic world deployment.

Geometry is concept-independent: band columns are padded from their floor up to
a configurable per-concept height.  The concept SLAT only supplies appearance.
This makes the pipeline work for any prompt, not just wall/road/river.

Per-concept independence: each concept starts from the original env coords,
builds its own padded sparse tensor, samples its own env+concept SLATs, and
decodes.  Nothing is shared between concepts, so decode cannot corrupt the next
iteration.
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

PROMPTS = {
    "wall": (
        "A long continuous light gray stone and brick defensive wall seen from "
        "directly overhead, clean even light-gray stone blocks, flat bright "
        "sunlit wall top, a single connected fortified wall, aerial top-down "
        "view on flat ground"
    ),
    "road": (
        "A long continuous paved asphalt road seen from directly overhead, flat "
        "smooth dark gray asphalt surface, a single connected road path with "
        "gentle curves, aerial top-down view on flat ground"
    ),
    "river": (
        "A long continuous clear river seen from directly overhead, smooth blue "
        "water surface with gentle ripples, a single connected water channel "
        "with gentle curves, aerial top-down view on flat ground"
    ),
}

PAD_Z = {"wall": 48, "road": 30, "river": 30}


def _argv():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concepts", nargs="+", default=["wall", "road", "river"])
    ap.add_argument("--z_target", type=int, default=30,
                    help="default pad height (per-concept --<name>_z overrides)")
    for _c, _z in PAD_Z.items():
        ap.add_argument(f"--{_c}_z", type=int, default=_z)
    ap.add_argument("--core_thresh", type=float, default=0.5)
    ap.add_argument("--half_width", type=float, default=3.5)
    ap.add_argument("--shoulder", type=float, default=2.0)
    ap.add_argument("--out", default="outputs/probe_v9_final")
    return ap.parse_args()


def run_single_concept(concept: str, *, out: str, wall_z=48, road_z=30, river_z=30,
                       core_thresh=0.5, half_width=3.5, shoulder=2.0):
    """Run one concept in a fresh process so decode side effects cannot leak."""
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

    pipe = load_trellis_text_pipeline(); dev = pipe.device
    world_vox = world_size_for_grid(5, 5, window_size=64, overlap_ratio=0.5)
    windows = build_overlapping_windows(world_vox, window_size=64, overlap_ratio=0.5)
    extent = max(max(w.end[0] for w in windows), max(w.end[1] for w in windows)) / 64.0

    env = torch.load(f"{ENV_RUN}/cache/world_coords.pt", weights_only=True).cpu().int()
    planar = env[:, 1:3].double() / 64.0
    wcol = skeleton_distance_weights(
        MAP, "black", planar.numpy(), extent=extent,
        half_width=half_width, shoulder=shoulder)
    core_cols = {(int(r[1]), int(r[2])) for r, ww in zip(env.numpy(), wcol)
                 if ww > core_thresh}
    col_z: dict = {}
    for r in env.numpy():
        col_z.setdefault((r[1], r[2]), []).append(int(r[3]))
    n_env = env.shape[0]

    z_target = {"wall": wall_z, "road": road_z, "river": river_z}.get(
        concept, {"wall": wall_z, "road": road_z, "river": river_z}.get("wall", 42))
    drop = set()
    for i, r in enumerate(env.numpy()):
        if (int(r[1]), int(r[2])) in core_cols and int(r[3]) > z_target:
            drop.add(i)
    keep = torch.tensor([i not in drop for i in range(n_env)])
    base = env[keep]
    col_band = {}
    for r in base.numpy():
        if (int(r[1]), int(r[2])) in core_cols:
            col_band.setdefault((r[1], r[2]), []).append(int(r[3]))
    new_rows = []
    for (x, y) in core_cols:
        zs = col_band.get((x, y), [])
        zfloor = min(zs) if zs else 29
        for z in range(zfloor, z_target + 1):
            if z not in zs:
                new_rows.append([0, x, y, z])
    new = (torch.tensor(new_rows, dtype=torch.int32)
           if new_rows else torch.zeros(0, 4, dtype=torch.int32))
    coords_c = torch.cat([base, new], 0)
    is_c = torch.cat([torch.zeros(base.shape[0], dtype=torch.bool),
                      torch.ones(new.shape[0], dtype=torch.bool)])
    print(f"[{concept}] pad height={z_target} keep={base.shape[0]} pad={new.shape[0]} total={coords_c.shape[0]}")

    ot_dir = Path(ENV_RUN) / "cache" / "ot_conds_slat"
    ot_env = [torch.load(ot_dir / f"win_{wi}.pt", weights_only=True).to(dev)
              for wi in range(len(windows))]
    cond_dir = Path(ENV_RUN) / "cache"
    city_c = torch.load(cond_dir / "day_city" / "cond.pt", weights_only=True)["cond"].to(dev)
    forest_c = torch.load(cond_dir / "forest_green" / "cond.pt", weights_only=True)["cond"].to(dev)
    merged_env = stack_conds([
        {"cond": city_c, "neg_cond": city_c},
        {"cond": forest_c, "neg_cond": forest_c},
    ])
    anchors_planar = [[0.0, 0.0], [4.0, 4.0]]

    def run_slat(coords_cpu, merged, ot, seed_v):
        coords_d = coords_cpu.to(dev).contiguous()
        out = sample_slat_world_multidiffusion(
            pipe, merged, coords_d, windows, anchors_planar, 1.25,
            steps=25, cfg_strength=7.5, cfg_interval=(0.5, 1.0),
            rescale_t=3.0, voxel_to_world=1 / 64, seed=seed_v,
            cond_fusion="ot", window_ot_conds=ot,
            one_hot_at_anchors=True, filament_guide=None)
        if not torch.equal(out.coords, coords_d):
            raise RuntimeError("SLAT reordered coords")
        return out.feats.to(dev)

    feats_env = run_slat(coords_c, merged_env, ot_env, seed_v=43)

    prompt = PROMPTS.get(concept, concept)
    cd = pipe.get_cond([prompt])
    merged_c = stack_conds([{"cond": cd["cond"], "neg_cond": cd["neg_cond"]}] * 2)
    ot_c = [cd["cond"].to(dev) for _ in windows]
    feats_c = run_slat(coords_c, merged_c, ot_c, seed_v=43)

    is_c_d = is_c.to(dev); coords_d = coords_c.to(dev)
    feats = torch.where(is_c_d[:, None], feats_c, feats_env)
    slat = sp.SparseTensor(feats=feats, coords=coords_d)
    out_root = Path(out); out_root.mkdir(parents=True, exist_ok=True)
    sub = out_root / concept; sub.mkdir(parents=True, exist_ok=True)
    ply = decode_slat_windows_logit_blend(
        pipe, slat, coords_d, windows, str(sub),
        tile_span=1.0, overlap_ratio=0.5, flip_y=True,
        world_voxel=tuple(world_vox), sigma_vox=16.0, emit_mode="overlap",
        kernel_sigma_local=0.1, min_opacity=0.01, opacity_mode="coverage")
    print(f"[{concept}] decode {ply}")

    sys.path.insert(0, str(_ROOT / "scripts"))
    from render_tile_previews import render_ply
    render_ply(ply, str(sub / "previews"), res=1000,
               views="top,oblique", kernel_size=0.1, world_y_up=True)


def main():
    args = _argv()
    out = args.out
    Path(out).mkdir(parents=True, exist_ok=True)
    for concept in args.concepts:
        z_args = {
            "wall_z": args.wall_z,
            "road_z": args.road_z,
            "river_z": args.river_z,
            "core_thresh": args.core_thresh,
            "half_width": args.half_width,
            "shoulder": args.shoulder,
        }
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--concept", concept, "--out", out,
            *(f"--{k}={v}" for k, v in z_args.items()),
        ]
        print(f"\n[runner] {' '.join(cmd)}")
        import subprocess
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    if "--concept" in sys.argv:
        # child mode
        ap = argparse.ArgumentParser()
        ap.add_argument("--concept")
        ap.add_argument("--out")
        for k in ("wall_z", "road_z", "river_z"):
            ap.add_argument(f"--{k}", type=int, default=PAD_Z.get(k.replace("_z", ""), 30))
        ap.add_argument("--core_thresh", type=float, default=0.5)
        ap.add_argument("--half_width", type=float, default=3.5)
        ap.add_argument("--shoulder", type=float, default=2.0)
        cargs = ap.parse_args()
        run_single_concept(
            cargs.concept, out=cargs.out,
            wall_z=cargs.wall_z, road_z=cargs.road_z, river_z=cargs.river_z,
            core_thresh=cargs.core_thresh, half_width=cargs.half_width, shoulder=cargs.shoulder)
    else:
        main()
