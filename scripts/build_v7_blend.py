#!/usr/bin/env python3
"""Build v7 staging: blend env + road SLAT feats by the filament soft weight.

    f_blend(p) = (1 − w(p)) · f_env(p) + w(p) · f_road(p)

Both worlds share identical coords (geometry pre-aligned), so this is the
"seam fusion" of two appearances in SLAT space. The staging dir is a copy of
the env run with ``cache/world_slat.pt`` replaced; decode it with
``redecode_from_coords.py --reuse_slat``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_run", default="outputs/anchorworld_5x5_reslat_baseline_seed42")
    ap.add_argument("--road_run", default="outputs/anchorworld_5x5_roadboth_probe")
    ap.add_argument("--staging", default="outputs/anchorworld_5x5_v7_staging")
    ap.add_argument("--w_power", type=float, default=1.0,
                    help="exponent on filament weight (>1 narrows the road core)")
    ap.add_argument("--half_width", type=float, default=0.0,
                    help="road half-width in world VOXELS independent of ink (0=use field)")
    ap.add_argument("--shoulder", type=float, default=2.0,
                    help="soft shoulder width in voxels when --half_width>0")
    args = ap.parse_args()

    from core.topo_field import FilamentField, parse_filament_map

    env_run = Path(args.env_run); road_run = Path(args.road_run); staging = Path(args.staging)
    env = torch.load(env_run / "cache/world_slat.pt", weights_only=True)
    road = torch.load(road_run / "cache/world_slat.pt", weights_only=True)
    if not torch.equal(env["coords"], road["coords"]):
        raise SystemExit("env and road coords differ")
    coords = env["coords"]

    # Filament weight per point (world planar from global voxel coords).
    classes = [
        {"name": "road", "color": "black", "appearance": [0.46, 0.46, 0.47], "prompt": "x"}
    ]
    parsed = parse_filament_map("assets/topology_maps/random_road_map_rot180.png", classes)
    planar = coords[:, 1:3].double() / 64.0  # world units (extent 3)

    if float(args.half_width) > 0.0:
        # Road width independent of ink: distance to skeleton in WORLD VOXELS.
        from PIL import Image
        from scipy.ndimage import distance_transform_edt, map_coordinates
        from skimage.morphology import skeletonize
        from core.topo_field import _resolve_color

        map_img = np.asarray(Image.open("assets/topology_maps/random_road_map_rot180.png").convert("RGB")) / 255.0
        H, W = map_img.shape[:2]
        band = np.mean(np.abs(map_img - 0.0), axis=-1) <= 0.25
        skel = skeletonize(band)
        d_px = distance_transform_edt(~skel)
        px_per_wvox = (max(H, W) / 3.0) / 64.0  # map px per world voxel
        d_wvox = d_px / px_per_wvox
        hw = float(args.half_width); sh_w = float(args.shoulder)
        w_img = np.clip(1.0 - (d_wvox - hw) / sh_w, 0.0, 1.0)
        # world planar (flip_y) → map px; sample bilinearly
        u = planar[:, 0] / 3.0 * (W - 1)
        v = (1.0 - planar[:, 1] / 3.0) * (H - 1)
        w0 = map_coordinates(w_img, [v, u], order=1, mode="nearest")
    else:
        field = FilamentField(parsed, extent=3.0, flip_y=True)
        w0 = field.at_points(planar.numpy())[:, 0]
        w0 = w0 ** float(args.w_power)
    w = torch.as_tensor(np.clip(w0, 0.0, 1.0), dtype=env["feats"].dtype)[:, None]

    blend_feats = env["feats"] * (1.0 - w) + road["feats"] * w

    # Copy env run → staging, replace world_slat.pt.
    if staging.exists():
        shutil.rmtree(staging)
    shutil.copytree(env_run, staging)
    torch.save(
        {"feats": blend_feats, "coords": coords},
        staging / "cache/world_slat.pt",
    )
    n_on = int((w[:, 0] > 0.5).sum())
    print(f"[v7] staging={staging} feats blended; points w>.5={n_on} "
          f"w mean={float(w.mean()):.3f}")


if __name__ == "__main__":
    main()
