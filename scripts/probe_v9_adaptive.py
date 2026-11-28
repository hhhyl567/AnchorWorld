#!/usr/bin/env python3
"""v9 adaptive: terrain-following pad + feathered band edges + per-voxel blend.

Improvements over probe_v9_concepts.py:
1. Terrain-adaptive: each band column is padded to ``ground(col) + offset``,
   where ground(col) is the local floor of that column.  This prevents cutting
   off city skyscrapers or floating above low terrain.
2. Feathered geometry: padded height tapers to zero across the band shoulder,
   so the element edge meets the ground smoothly instead of a hard cliff.
3. Feathered appearance: concept/environment SLAT features are blended by the
   skeleton-distance weight ``w`` per voxel, giving a soft transition zone.

Each concept runs in a fresh subprocess to avoid decode side effects.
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

# Offset relative to the local column ground height.
OFFSET = {"wall": 18, "road": 0, "river": -3}


def _argv():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concepts", nargs="+", default=["wall", "road", "river"])
    ap.add_argument("--offset", type=int, default=0,
                    help="default offset (per-concept --<name>_offset overrides)")
    for _c, _o in OFFSET.items():
        ap.add_argument(f"--{_c}_offset", type=int, default=_o)
    ap.add_argument("--core_w", type=float, default=0.9,
                    help="weight above which full pad height is applied")
    ap.add_argument("--shoulder_w", type=float, default=0.1,
                    help="weight below which no pad is applied")
    ap.add_argument("--ground_pct", type=float, default=10.0,
                    help="percentile of column z used as ground height")
    ap.add_argument("--half_width", type=float, default=3.5)
    ap.add_argument("--shoulder", type=float, default=2.0)
    ap.add_argument("--out", default="outputs/probe_v9_adaptive")
    return ap.parse_args()


def run_single_concept(concept: str, *, out: str, offset: int,
                       core_w=0.9, shoulder_w=0.1, ground_pct=10.0,
                       half_width=3.5, shoulder=2.0):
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
    w_all = skeleton_distance_weights(
        MAP, "black", planar.numpy(), extent=extent,
        half_width=half_width, shoulder=shoulder)

    # group env by column, keeping indices
    col_z: dict = {}
    for idx, r in enumerate(env.numpy()):
        col_z.setdefault((r[1], r[2]), []).append((idx, int(r[3])))

    env_keep = np.ones(env.shape[0], dtype=bool)
    env_blend = np.zeros(env.shape[0], dtype=np.float32)
    new_rows, blend_w = [], []

    for (x, y), idx_zs in col_z.items():
        idxs, zs = zip(*idx_zs)
        sample_idx = idxs[0]
        w = float(w_all[sample_idx])
        if w <= shoulder_w:
            continue
        ground = int(np.percentile(zs, ground_pct))
        geo_alpha = min(1.0, (w - shoulder_w) / max(core_w - shoulder_w, 1e-6))
        geo_target = ground + int(round(geo_alpha * offset))
        zmin = min(zs)

        if offset >= 0:
            for i in idxs:
                env_blend[i] = w
            for z in range(zmin, geo_target + 1):
                if z not in zs:
                    new_rows.append([0, x, y, z])
                    blend_w.append(w)
        else:
            # sunken: keep existing voxels but give them concept appearance,
            # so the water column has full volume instead of carving white holes.
            for i in idxs:
                env_blend[i] = w
            for z in range(zmin, geo_target + 1):
                if z not in zs:
                    new_rows.append([0, x, y, z])
                    blend_w.append(w)

    base = env[torch.from_numpy(env_keep)]
    new = (torch.tensor(new_rows, dtype=torch.int32)
           if new_rows else torch.zeros(0, 4, dtype=torch.int32))
    coords_c = torch.cat([base, new], 0)
    blend_np = np.concatenate([env_blend[env_keep], np.array(blend_w, dtype=np.float32)])
    blend_t = torch.from_numpy(blend_np).to(dev).clamp(0, 1)
    is_c = blend_t > 0
    print(f"[{concept}] offset={offset} base={base.shape[0]} pad={new.shape[0]} total={coords_c.shape[0]} "
          f"max_w={blend_np.max():.2f}")

    # SLATs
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

    coords_d = coords_c.to(dev)
    wmat = blend_t.clamp(0, 1)[:, None]
    feats = (1 - wmat) * feats_env + wmat * feats_c
    slat = sp.SparseTensor(feats=feats, coords=coords_d)
    sub = Path(out) / concept; sub.mkdir(parents=True, exist_ok=True)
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
        offset = getattr(args, f"{concept}_offset", OFFSET.get(concept, args.offset))
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--concept", concept, "--out", out,
            "--offset", str(offset),
            "--core_w", str(args.core_w),
            "--shoulder_w", str(args.shoulder_w),
            "--ground_pct", str(args.ground_pct),
            "--half_width", str(args.half_width),
            "--shoulder", str(args.shoulder),
        ]
        print(f"\n[runner] {' '.join(cmd)}")
        import subprocess
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    if "--concept" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--concept")
        ap.add_argument("--out")
        ap.add_argument("--offset", type=int, default=0)
        ap.add_argument("--core_w", type=float, default=0.9)
        ap.add_argument("--shoulder_w", type=float, default=0.1)
        ap.add_argument("--ground_pct", type=float, default=10.0)
        ap.add_argument("--half_width", type=float, default=3.5)
        ap.add_argument("--shoulder", type=float, default=2.0)
        cargs = ap.parse_args()
        run_single_concept(
            cargs.concept, out=cargs.out, offset=cargs.offset,
            core_w=cargs.core_w, shoulder_w=cargs.shoulder_w,
            ground_pct=cargs.ground_pct, half_width=cargs.half_width,
            shoulder=cargs.shoulder)
    else:
        main()
