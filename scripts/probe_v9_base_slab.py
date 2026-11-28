#!/usr/bin/env python3
"""v9 base-slab prototype: constrain SS to a low slab, apply concept cond inside the band via filament mix, clip above slab, then SLAT/decode.

Single 1x1 forest window. Tests whether a wall/road/river prompt can produce a
continuous footprint inside the map band when SS is height-limited to a
near-ground slab.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

MAP = "assets/topology_maps/forest_window_crop.png"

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


def _argv():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concept", default="wall")
    ap.add_argument("--slab_z", type=int, default=34,
                    help="max z voxel allowed for concept footprint (base slab top)")
    ap.add_argument("--half_width", type=float, default=3.5)
    ap.add_argument("--shoulder", type=float, default=2.0)
    return ap.parse_args()


def main():
    args = _argv()
    from core import _env  # noqa
    import torch
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_grid import (
        build_overlapping_windows, world_size_for_grid,
    )
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchorworld.world_multidiffusion import (
        sample_ss_world_multidiffusion,
        sample_slat_world_multidiffusion,
    )
    from core.anchorworld.decode_logit_blend import (
        decode_slat_windows_logit_blend,
    )
    from core.topo_field import (
        FilamentField, build_filament_conds, parse_filament_map,
    )

    forest = (
        "A lush green forest and park landscape viewed straight down from above, "
        "dense green trees, grassy lawns, bushes and undergrowth, soft bright "
        "daylight, natural green woodland terrain, wide aerial terrain map, "
        "continuous canopy without circular clearings"
    )
    pipe = load_trellis_text_pipeline(); dev = pipe.device

    world = world_size_for_grid(1, 1, window_size=64, overlap_ratio=0.5)
    windows = build_overlapping_windows(world, window_size=64, overlap_ratio=0.5)
    extent = max(max(w.end[0] for w in windows), max(w.end[1] for w in windows)) / 64.0

    classes = [{
        "name": args.concept, "color": "black", "prompt": PROMPTS[args.concept],
    }]
    parsed = parse_filament_map(MAP, classes, feather_frac=0.012, color_tol=0.25)
    field = FilamentField(parsed, extent=extent, flip_y=True)
    fconds = build_filament_conds(pipe, parsed, device=dev)

    fc = pipe.get_cond([forest])["cond"].to(dev)
    merged = stack_conds([{"cond": fc, "neg_cond": fc}])

    # SS with filament mix + height slab
    filament_guide = {"field": field, "conds": fconds, "mode": "mix"}
    ss_gp = {
        "flat_anchor_indices": [0],
        "mode": "ceiling",
        "z_hi": args.slab_z // 4,  # SS resolution scale = 4
        "strength": 1.0,
    }

    coords, vox, z_s = sample_ss_world_multidiffusion(
        pipe, merged, windows, world,
        [[0.5, 0.5]], 0.5, steps=25, cfg_strength=7.5,
        cfg_interval=(0.5, 0.95), rescale_t=3.0, voxel_to_world=1 / 64, seed=42,
        cond_fusion="blend", filament_guide=filament_guide,
        ss_ground_plane=ss_gp)
    print(f"[SS] total coords before clip: {coords.shape[0]}")

    # Clip any voxel above slab in the band
    planar = coords[:, 1:3].double().cpu() / 64.0
    from core.topo_field import skeleton_distance_weights
    w = torch.as_tensor(skeleton_distance_weights(
        MAP, "black", planar.numpy(), extent=extent,
        half_width=args.half_width, shoulder=args.shoulder), device=coords.device)
    keep = (w <= 0.1) | (coords[:, 3] <= args.slab_z)
    coords = coords[keep].contiguous()
    print(f"[SS] after clip: {coords.shape[0]}")

    # SLAT: env + concept blend on the clipped coords
    slat = sample_slat_world_multidiffusion(
        pipe, merged, coords, windows, [[0.5, 0.5]], 0.5,
        steps=25, cfg_strength=7.5, cfg_interval=(0.5, 1.0),
        rescale_t=3.0, voxel_to_world=1 / 64, seed=43,
        cond_fusion="blend", filament_guide=filament_guide)

    out = Path("outputs/probe_v9_base_slab") / args.concept
    out.mkdir(parents=True, exist_ok=True)
    ply = decode_slat_windows_logit_blend(
        pipe, slat, coords, windows, str(out),
        tile_span=1.0, overlap_ratio=0.5, flip_y=True,
        world_voxel=tuple(world), sigma_vox=16.0, emit_mode="overlap",
        kernel_sigma_local=0.03, min_opacity=0.01, opacity_mode="multiply")
    print("[decode]", ply)

    sys.path.insert(0, str(_ROOT / "scripts"))
    from render_tile_previews import render_ply
    render_ply(ply, str(out / "previews"), res=800,
               views="top,oblique", kernel_size=0.1, world_y_up=True)


if __name__ == "__main__":
    main()
