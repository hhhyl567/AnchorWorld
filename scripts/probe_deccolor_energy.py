#!/usr/bin/env python3
"""Single-window probe: decoded-COLOR energy (no rasterizer) paves the band.

    feats ─► spconv GS decoder ─► 32 gaussians/voxel ─► per-voxel mean color
    E = Σ_voxel w · ‖color_voxel − road_gray‖²   (gradient masked to band)

Verifies (1) the 32-gaussian output grouping is per input voxel, and (2) after
normalised steps the band voxels go gray while off-band colour is unchanged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

SH_C0 = 0.28209479177387814
ROAD = torch.tensor([0.46, 0.46, 0.47])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--kappa", type=float, default=0.5)
    args = ap.parse_args()

    from core import _env  # noqa: F401
    import trellis.modules.sparse as sp
    from core.trellis_text import load_trellis_text_pipeline
    from core.topo_field import FilamentField, parse_filament_map

    pipe = load_trellis_text_pipeline()
    dev = pipe.device
    dec = pipe.models["slat_decoder_gs"]

    d = torch.load(
        "outputs/anchorworld_5x5_reslat_baseline_seed42/cache/world_slat.pt",
        weights_only=True,
    )
    m = (d["coords"][:, 1] < 64) & (d["coords"][:, 2] < 64)
    coords = d["coords"][m].to(dev).int()
    nv = int(m.sum())
    base_feats = d["feats"][m].to(dev)

    classes = [{"name": "road", "color": "black", "appearance": ROAD.tolist(), "prompt": "x"}]
    parsed = parse_filament_map("assets/topology_maps/random_road_map_rot180.png", classes)
    field = FilamentField(parsed, extent=3.0, flip_y=True)
    plan = coords[:, 1:3].double().cpu() / 64.0
    w = torch.as_tensor(field.at_points(plan.numpy())[:, 0], device=dev)
    band = w > 1e-3
    print(f"[probe] voxels={nv} band={int(band.sum())}")

    def voxel_color(fc: torch.Tensor, *, check_group: bool = False):
        g = dec(sp.SparseTensor(feats=fc, coords=coords))[0]
        ng = g.get_xyz.shape[0]
        k = ng // nv
        if ng % nv:
            raise RuntimeError(f"{ng} gaussians not divisible by {nv} voxels")
        xyz = g.get_xyz.reshape(nv, k, 3)
        sh = g.get_features.reshape(nv, k, -1).mean(1)
        rgb = torch.clamp(sh * SH_C0 + 0.5, 0.0, 1.0)
        if check_group:
            # Within a group, planar xyz spread should be far smaller than the
            # between-group spacing if groups map to one input voxel each.
            with torch.no_grad():
                spread = xyz[..., :2].std(1).mean()
                print(f"[probe] k={k} within-group planar spread={float(spread):.4f} "
                      f"(gaussian cube spans ~1)")
        return rgb

    with torch.no_grad():
        voxel_color(base_feats, check_group=True)

    feats = base_feats.clone().requires_grad_(True)
    target = ROAD.to(dev)
    for s in range(args.steps):
        rgb = voxel_color(feats)
        resid = (rgb - target).pow(2).mean(-1)
        E = (w * resid).sum() / w.sum().clamp_min(1e-8)
        g = torch.autograd.grad(E, feats)[0]
        g = g * band[:, None]
        gr = g.pow(2).mean().sqrt().clamp_min(1e-9)
        with torch.no_grad():
            feats.add_(-args.kappa * g / gr)
        if s % 4 == 0 or s == args.steps - 1:
            with torch.no_grad():
                bc = rgb[band].mean(0)
                oc = rgb[~band].mean(0)
            print(f"step {s:2d} E={float(E):.4f} band RGB={(bc*255).cpu().numpy().round(1)} "
                  f"off-band RGB={(oc*255).cpu().numpy().round(1)}")


if __name__ == "__main__":
    main()
