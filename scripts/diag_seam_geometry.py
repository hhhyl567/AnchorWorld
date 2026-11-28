"""diag_seam_geometry.py — quantify seam surface steps in decoded AnchorWorld.

Geometry (tile_span=1, stride=0.5, half-overlap; decoder model coords in
[-0.5,0.5]):
  window (ix,iy) covers PLY x ∈ [ix*s-0.5, ix*s+0.5],
                          PLY z ∈ [-iy*s-0.5, -iy*s+0.5].
  Core/Voronoi boundary between adjacent windows is the midpoint of centers:
    row seam (horizontal line, const PLY z): z* = -(iy+0.5)*s
    col seam (vertical line,   const PLY x): x* =  (ix+0.5)*s

Two measurements:

1. Per-window RAW PLYs (win_*/mesh.ply, before opacity feathering) of an
   adjacent window pair: both windows decode the SAME shared SLAT voxels in
   the overlap slab, each with a different crop/context.  Compare their
   rasterized top surfaces as a function of distance to the seam.

2. Final gaussians_scene.ply: surface-height and opacity-mass modulation at
   every interior seam vs tile core, for rows and columns separately.

Usage:
    python scripts/diag_seam_geometry.py --run outputs/diag_diagonal_overlap_coverage
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _read_vertices(p: Path):
    ply = PlyData.read(str(p))
    v = np.array(ply["vertex"].data.copy())
    op = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))
    op = np.where(np.isfinite(op), op, (v["opacity"] > 0).astype(np.float64))
    return (
        v["x"].astype(np.float64),
        v["y"].astype(np.float64),
        v["z"].astype(np.float64),
        op,
    )


def load_window_vertices(run: Path, ix: int, iy: int, tile_span: float, stride: float):
    p = run / f"win_{ix},{iy}" / "mesh.ply"
    if not p.is_file():
        return None
    x, y, z, op = _read_vertices(p)
    x = x * tile_span + ix * stride
    y = y * tile_span * -1.0  # export flip_y
    z = z * tile_span - iy * stride
    return x, y, z, op


def raster_top(x, y, z, op, xlim, zlim, bins=96, q=90.0, op_min=0.5):
    m = (x >= xlim[0]) & (x < xlim[1]) & (z >= zlim[0]) & (z < zlim[1]) & (op > op_min)
    if m.sum() < 4 * bins:
        return None
    xb = np.clip(((x[m] - xlim[0]) / (xlim[1] - xlim[0]) * bins).astype(int), 0, bins - 1)
    zb = np.clip(((z[m] - zlim[0]) / (zlim[1] - zlim[0]) * bins).astype(int), 0, bins - 1)
    H = np.full((bins, bins), np.nan)
    key = zb * bins + xb
    order = np.argsort(key, kind="stable")
    keys, counts = np.unique(key[order], return_counts=True)
    ys = y[m][order]
    start = 0
    for k, c in zip(keys, counts):
        if c >= 3:
            H[k // bins, k % bins] = np.percentile(ys[start : start + c], q)
        start += int(c)
    return H


def pair_analysis(run: Path, stride: float, tile_span: float):
    bins = 96
    # strips through the interior of windows ix=2 / iy=2 (model coords ±0.5)
    x_strip = (0.6, 1.4)    # window ix=2 PLY x ∈ [0.5, 1.5]
    z_strip = (-1.4, -0.6)  # window iy=2 PLY z ∈ [-1.5, -0.5]
    print("=== adjacent-window disagreement on shared overlap voxels (raw PLYs) ===")
    print("d = distance from the Voronoi/core seam in units of stride (0=seam, .5=overlap edge)")
    for kind, pairs in (
        ("ROW seam (iy pairs)", [(2, k, 2, k + 1) for k in (1, 2)]),
        ("COL seam (ix pairs)", [(k, 2, k + 1, 2) for k in (1, 2)]),
    ):
        print(f"-- {kind}")
        for ax, ay, bx, by in pairs:
            a = load_window_vertices(run, ax, ay, tile_span, stride)
            b = load_window_vertices(run, bx, by, tile_span, stride)
            if a is None or b is None:
                continue
            if kind.startswith("ROW"):
                seam = -(ay + 0.5) * stride
                slab = (seam - 0.5 * stride, seam + 0.5 * stride)  # shared overlap, width stride
                zlim, xlim = slab, x_strip
            else:
                seam = (ax + 0.5) * stride
                slab = (seam - 0.5 * stride, seam + 0.5 * stride)
                xlim, zlim = slab, z_strip
            Ha = raster_top(*a, xlim=xlim, zlim=zlim, bins=bins)
            Hb = raster_top(*b, xlim=xlim, zlim=zlim, bins=bins)
            if Ha is None or Hb is None:
                print(f"   pair ({ax},{ay})/({bx},{by}): insufficient data")
                continue
            both = ~(np.isnan(Ha) | np.isnan(Hb))
            za = (np.arange(bins) + 0.5) / bins
            xa = (np.arange(bins) + 0.5) / bins
            Z, X = np.meshgrid(za, xa, indexing="ij")
            if kind.startswith("ROW"):
                d = np.abs(Z - 0.5)
            else:
                d = np.abs(X - 0.5)
            diff = Ha - Hb
            dd = d[both]
            dh = diff[both]
            print(
                f"   win ({ax},{ay}) vs ({bx},{by}): |Δh| mean={np.abs(dh).mean():.4f} "
                f"rms={np.sqrt((dh**2).mean()):.4f} signed={dh.mean():+.4f} tile"
            )
            for lo, hi in ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5)):
                sel = (dd >= lo) & (dd < hi)
                if sel.sum() > 30:
                    print(
                        f"     d∈[{lo:.2f},{hi:.2f}): n={sel.sum():4d} rms={np.sqrt((dh[sel]**2).mean()):.4f} "
                        f"signed={dh[sel].mean():+.4f}"
                    )


def scene_analysis(run: Path, stride: float, tile_span: float, grid: int, bins=840):
    x, y, z, op = _read_vertices(run / "gaussians_scene.ply")
    extent = (grid - 1) * stride + tile_span  # 3.0 for 5x5
    xmin, zmin = -0.5 * tile_span, -(grid - 1) * stride - 0.5 * tile_span  # -0.5, -2.5
    m = (op > 0.5) & (x >= xmin) & (x < xmin + extent) & (z >= zmin) & (z < zmin + extent)
    x, y, z = x[m], y[m], z[m]
    xb = np.clip(((x - xmin) / extent * bins).astype(int), 0, bins - 1)
    zb = np.clip(((z - zmin) / extent * bins).astype(int), 0, bins - 1)
    H = np.full((bins, bins), np.nan)
    D = np.zeros((bins, bins))
    key = zb * bins + xb
    order = np.argsort(key, kind="stable")
    keys, counts = np.unique(key[order], return_counts=True)
    ys = y[order]
    start = 0
    for k, c in zip(keys, counts):
        if c >= 3:
            H[k // bins, k % bins] = np.percentile(ys[start : start + c], 90.0)
        D[k // bins, k % bins] = c
        start += int(c)
    bps = bins / extent  # bins per tile unit
    margin = int(0.35 * tile_span * bps)  # avoid ragged world borders

    def bands(center_unit, axis):
        origin = xmin if axis == "x" else zmin
        p = int((center_unit - origin) * bps)
        seam = slice(p - 3, p + 4)
        c1p, c2p = p - int(0.25 * tile_span * bps), p + int(0.25 * tile_span * bps)
        core1 = slice(c1p - 3, c1p + 4)
        core2 = slice(c2p - 3, c2p + 4)
        return seam, core1, core2

    print("\n=== final scene: seam vs core (top-surface y / point density) ===")
    for name, axis, centers in (
        ("ROW seams", "z", [-(iy + 0.5) * stride for iy in range(grid - 1)]),
        ("COL seams", "x", [(ix + 0.5) * stride for ix in range(grid - 1)]),
    ):
        sh, ch, sd_, cd_ = [], [], [], []
        for c in centers:
            seam, core1, core2 = bands(c, axis)
            if axis == "z":
                hs = H[seam, margin:-margin]
                h1 = H[core1, margin:-margin]
                h2 = H[core2, margin:-margin]
                ds = D[seam, margin:-margin]
                d1 = D[core1, margin:-margin]
                d2 = D[core2, margin:-margin]
            else:
                hs = H[margin:-margin, seam]
                h1 = H[margin:-margin, core1]
                h2 = H[margin:-margin, core2]
                ds = D[margin:-margin, seam]
                d1 = D[margin:-margin, core1]
                d2 = D[margin:-margin, core2]
            sh.append(np.nanmean(hs))
            ch += [np.nanmean(h1), np.nanmean(h2)]
            sd_.append(ds.mean())
            cd_ += [d1.mean(), d2.mean()]
        print(
            f"{name}: top y seam={np.mean(sh):+.4f} core={np.mean(ch):+.4f} "
            f"drop(core-seam)={np.mean(ch)-np.mean(sh):+.4f} tile | "
            f"density seam/core={np.mean(sd_)/np.mean(cd_):.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--grid", type=int, default=5)
    args = ap.parse_args()
    run = Path(args.run)
    if not run.is_absolute():
        run = _ROOT / run
    meta = json.loads((run / "gaussians_scene_meta.json").read_text())
    stride = float(meta.get("stride", 0.5))
    tile_span = float(meta.get("tile_span", 1.0))
    print(f"=== {run.name} (opacity_mode={meta.get('opacity_mode', '-')}) ===")
    pair_analysis(run, stride, tile_span)
    scene_analysis(run, stride, tile_span, args.grid)


if __name__ == "__main__":
    main()
