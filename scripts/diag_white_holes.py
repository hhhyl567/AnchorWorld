#!/usr/bin/env python3
"""Overlay SS occupancy on a top-view PNG; count keep-clipped Gaussians.

White-hole attribution (§0.22 leftover):
  - holes with SS occupancy → decode/opacity keep problem
  - holes without SS → sampling sparse structure

Usage:
  python scripts/diag_white_holes.py \\
    --run outputs/anchorworld_5x5_diagonal_daycity_forest_ot_s80_zflip_seed42 \\
    [--png .../previews/gaussians_scene_top.png]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_coords(run: Path) -> np.ndarray:
    c = torch.load(run / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    return c[:, 1:].numpy().astype(np.float64)


def _raster_ss(xyz: np.ndarray, world=(192, 192, 64), res=800) -> np.ndarray:
    """Top-down occupancy: voxel (x,y) → image; flip y so top=high iy (match render up)."""
    sx, sy, _ = world
    occ = np.zeros((sy, sx), dtype=np.uint8)
    xi = np.clip(xyz[:, 0].astype(np.int32), 0, sx - 1)
    yi = np.clip(xyz[:, 1].astype(np.int32), 0, sy - 1)
    occ[yi, xi] = 1
    # image: row 0 = high y (iy large) to match top camera up=(0,0,-1)
    occ = np.flipud(occ)
    img = Image.fromarray(occ * 255, mode="L").resize((res, res), Image.NEAREST)
    return np.asarray(img, dtype=np.float64) / 255.0


def _white_mask(png: Path, thresh: float = 0.92) -> np.ndarray:
    im = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64) / 255.0
    # near-white and low chroma
    mx = im.max(axis=2)
    mn = im.min(axis=2)
    return (mx > thresh) & ((mx - mn) < 0.08)


def _ply_keep_stats(run: Path) -> dict:
    meta_path = run / "gaussians_scene_meta.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text())
    raw = meta.get("num_gaussians_raw")
    kept = meta.get("num_gaussians_kept") or meta.get("num_gaussians")
    out = {"raw": raw, "kept": kept}
    if raw and kept is not None and raw > 0:
        out["keep_frac"] = float(kept) / float(raw)
        out["dropped"] = int(raw) - int(kept)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--png", default=None)
    ap.add_argument("--out", default=None, help="overlay PNG path")
    ap.add_argument("--thresh", type=float, default=0.92)
    args = ap.parse_args()

    run = Path(args.run)
    if not run.is_absolute():
        run = _ROOT / run
    png = Path(args.png) if args.png else run / "previews" / "gaussians_scene_top.png"
    if not png.is_absolute():
        png = _ROOT / png

    xyz = _load_coords(run)
    ss = _raster_ss(xyz, res=Image.open(png).size[0])
    white = _white_mask(png, thresh=args.thresh)
    render = np.asarray(Image.open(png).convert("L"), dtype=np.float64) / 255.0
    from numpy.lib.stride_tricks import sliding_window_view

    # content = not white; dilate then erode → interior band of the painted scene
    painted = (~white).astype(np.uint8)
    if painted.shape[0] >= 9 and painted.shape[1] >= 9:
        pad = np.pad(painted, 4)
        dil = sliding_window_view(pad, (9, 9)).max(axis=(-2, -1))
        # erode dilated mask to get interior (drop outer fringe)
        pad2 = np.pad(dil.astype(np.uint8), 6)
        interior = sliding_window_view(pad2, (13, 13)).min(axis=(-2, -1)).astype(bool)
    else:
        interior = painted.astype(bool)

    white_in = white & interior
    hole_with_ss = white_in & (ss > 0.5)
    hole_no_ss = white_in & (ss <= 0.5)

    n = max(int(white_in.sum()), 1)
    print(f"run={run.name}")
    print(f"  interior_px={int(interior.sum())}  white_interior={int(white_in.sum())} px")
    print(f"  hole_with_ss={int(hole_with_ss.sum())} ({100*hole_with_ss.sum()/n:.1f}% of white) → decode/opacity")
    print(f"  hole_no_ss={int(hole_no_ss.sum())} ({100*hole_no_ss.sum()/n:.1f}% of white) → SS sparse")
    print(f"  ss_cover={100*(ss>0.5).mean():.1f}% of image")
    ks = _ply_keep_stats(run)
    if ks:
        print(
            f"  gaussians keep={ks.get('kept')} / raw={ks.get('raw')} "
            f"frac={ks.get('keep_frac', float('nan')):.4f} dropped={ks.get('dropped')}"
        )

    # overlay: R=holes w/ SS, G=SS, B=render; yellow-ish = holes without SS
    overlay = np.stack(
        [
            np.clip(render * 0.45 + hole_with_ss.astype(np.float64) * 0.55 + hole_no_ss.astype(np.float64) * 0.7, 0, 1),
            np.clip(render * 0.45 + (ss > 0.5).astype(np.float64) * 0.25 + hole_no_ss.astype(np.float64) * 0.5, 0, 1),
            np.clip(render * 0.5, 0, 1),
        ],
        axis=2,
    )
    out = Path(args.out) if args.out else run / "previews" / "white_hole_overlay.png"
    if not out.is_absolute():
        out = _ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((overlay * 255).astype(np.uint8)).save(out)
    ss_path = out.with_name("ss_top_raster.png")
    Image.fromarray((ss * 255).astype(np.uint8)).save(ss_path)
    print(f"  wrote {out}")
    print(f"  wrote {ss_path}")


if __name__ == "__main__":
    main()
