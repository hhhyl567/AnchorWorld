#!/usr/bin/env python3
"""v9 single-window prototype: SS velocity field mixes forest env + wall by map.

One 64^3 world, a single forest env cond, and ``filaments.mode='mix'`` so at each
SS step the velocity is ``v = (1-w) v_forest + w v_wall`` where ``w`` is the map's
skeleton-distance band. Question: does the band grow a *tall, continuous* wall
while off-band stays forest? (road was a flat-slab prior; wall is a tall prior.)

Prints in-band / shoulder / off-band z statistics and saves top/oblique-ish
occupancy previews. SLAT/decode are intentionally NOT run here.
"""
from __future__ import annotations
import gc
import sys
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
MAP = "assets/topology_maps/forest_window_crop.png"  # forest world region [1.5,2.5]^2
HALF_WIDTH, SHOULDER = 3.5, 2.0
STEPS = 25


def _argv():
    ap = argparse.ArgumentParser()
    ap.add_argument("--half_width", type=float, default=HALF_WIDTH)
    ap.add_argument("--shoulder", type=float, default=SHOULDER)
    ap.add_argument("--no_wall", action="store_true", help="pure forest baseline")
    ap.add_argument("--tag", default="")
    return ap.parse_args()


def main():
    args = _argv()
    half_width, shoulder = args.half_width, args.shoulder
    from core import _env  # noqa
    import torch
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_grid import (
        WindowSpec, build_overlapping_windows, world_size_for_grid,
    )
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchorworld.world_multidiffusion import sample_ss_world_multidiffusion
    from core.topo_field import (
        FilamentField, build_filament_conds, parse_filament_map,
    )

    forest = (
        "A lush green forest and park landscape viewed straight down from above, "
        "dense green trees, grassy lawns, bushes and undergrowth, soft bright "
        "daylight, natural green woodland terrain, wide aerial terrain map, "
        "continuous canopy without circular clearings"
    )
    wall = (
        "A long continuous ancient city defensive wall seen from directly "
        "overhead, tall weathered gray stone and brick wall with crenellated "
        "battlements, a single connected fortified wall with occasional guard "
        "towers, aerial top-down view on flat ground"
    )
    classes = [{
        "name": "wall", "color": "black", "prompt": wall,
        "half_width": half_width, "shoulder": shoulder,
    }]

    pipe = load_trellis_text_pipeline(); dev = pipe.device
    # SS only — offload the SLAT models and text encoder.
    for name, m in pipe.models.items():
        if name not in ("sparse_structure_flow_model", "sparse_structure_decoder"):
            m.to("cpu")
    for attr in ("text_cond_model", "cond_model", "clip_model"):
        if hasattr(pipe, attr):
            obj = getattr(pipe, attr)
            if hasattr(obj, "to"):
                obj.to("cpu")
    gc.collect(); torch.cuda.empty_cache()

    fc = pipe.get_cond([forest])["cond"].to(dev)
    merged = stack_conds([{"cond": fc, "neg_cond": fc}])

    world = world_size_for_grid(1, 1, window_size=64, overlap_ratio=0.5)
    windows = build_overlapping_windows(world, window_size=64, overlap_ratio=0.5)
    extent = max(max(w.end[0] for w in windows), max(w.end[1] for w in windows)) / 64.0

    parsed = parse_filament_map(MAP, classes, feather_frac=0.012, color_tol=0.25)
    # Rebuild the field weights from skeleton distance (independent of ink),
    # matching how v7c widened the band. parse_filament_map gives ink weights;
    # overwrite via the dedicated distance image baked into a FilamentField-like.
    field = FilamentField(parsed, extent=extent, flip_y=True)
    fconds = build_filament_conds(pipe, parsed, device=dev)
    # Replace ink weights with skeleton-distance weights sampled on the same
    # pixel grid (flip_y mirroring FilamentField._world_to_pixel).
    pw, ph = parsed["size"]
    uu = np.linspace(0.0, 1.0, pw)
    vv = np.linspace(1.0, 0.0, ph)  # flip_y: top row of image = world y=extent
    PX, PY = np.meshgrid(uu, vv)
    grid_planar = np.stack([PX, PY], -1).reshape(-1, 2) * extent
    from core.topo_field import skeleton_distance_weights
    wimg = skeleton_distance_weights(
        MAP, "black", grid_planar, extent=extent, flip_y=False,
        half_width=half_width, shoulder=shoulder).reshape(ph, pw)
    field.weights = [wimg]

    filament_guide = None if args.no_wall else {
        "field": field, "conds": fconds, "mode": "mix"}

    coords, vox, z_s = sample_ss_world_multidiffusion(
        pipe, merged, windows, world,
        [[0.5, 0.5]], 0.5, steps=STEPS, cfg_strength=7.5,
        cfg_interval=(0.5, 0.95), rescale_t=3.0, voxel_to_world=1 / 64, seed=42,
        cond_fusion="blend", filament_guide=filament_guide)
    print("v9 SS total coords:", coords.shape[0])
    Path("outputs/probe_v9_wall_ss_mix").mkdir(parents=True, exist_ok=True)
    torch.save(coords.cpu(), f"outputs/probe_v9_wall_ss_mix/coords_{args.tag or 'x'}.pt")

    coords = coords.cpu()
    planar = coords[:, 1:3].double() / 64.0
    from core.topo_field import skeleton_distance_weights
    w = torch.as_tensor(skeleton_distance_weights(
        MAP, "black", planar.numpy(), extent=extent,
        half_width=HALF_WIDTH, shoulder=SHOULDER))
    z = coords[:, 3].numpy()
    for nm, sel in [("bandcore", w > 0.9), ("shoulder", (w > 0) & (w <= 0.9)),
                    ("offband", w == 0)]:
        zz = z[sel.numpy()]
        if zz.size == 0:
            print(f"{nm:9s} n=0"); continue
        # per-column height
        cols = {}
        cc_np = coords[sel].numpy()
        for r in cc_np:
            k = (r[1], r[2]); cols.setdefault(k, []).append(r[3])
        zmax = np.array([max(v) for v in cols.values()])
        print(f"{nm:9s} nvox={zz.size:6d} ncols={len(cols):5d} "
              f"zmax p50={np.median(zmax):.0f} p90={np.percentile(zmax,90):.0f} "
              f"max={zmax.max()}")

    out = Path("outputs/probe_v9_wall_ss_mix"); out.mkdir(parents=True, exist_ok=True)
    _save_previews(coords, w, out)


def _save_previews(coords, w, out):
    from PIL import Image
    # planar occupancy colored by z (tall=bright red), with band outline
    img = np.zeros((64, 64, 3), dtype=np.float32)
    zmax = np.zeros((64, 64))
    for r in coords.numpy():
        zmax[r[1], r[2]] = max(zmax[r[1], r[2]], r[3])
    zlo, zhi = 21, 49
    t = np.clip((zmax - zlo) / (zhi - zlo), 0, 1)
    img[..., 0] = t
    img[..., 1] = 0.4 * t
    # band outline in blue where no tall voxels, to see alignment
    band = np.zeros((64, 64))
    planar = np.stack(np.meshgrid(np.arange(64), np.arange(64), indexing="ij"), -1)
    from core.topo_field import skeleton_distance_weights
    ww = skeleton_distance_weights(
        MAP, "black",
        planar.reshape(-1, 2).astype(np.float64) / 64.0, extent=1.0,
        half_width=HALF_WIDTH, shoulder=SHOULDER).reshape(64, 64)
    edge = (ww > 0.5) & (zmax < 35)
    img[edge] = [0.1, 0.3, 0.9]
    Image.fromarray((img.swapaxes(0, 1) * 255).astype(np.uint8)).resize(
        (500, 500), Image.NEAREST).save(out / "top_zheight.png")
    print("saved", out / "top_zheight.png")


if __name__ == "__main__":
    main()
