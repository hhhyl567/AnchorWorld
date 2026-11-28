"""Seam scores on a fused gaussians_scene.ply.

Same definition for every run, so numbers are comparable even if they are not
bit-identical to the 2026-09-23 table.

Seams are the original half-overlap lattice (stride 0.5 tile) on a 5×5 world:
PLY x = (i+0.5)*0.5, PLY z = -(j+0.5)*0.5.

h_rms: rms of (top-y just on the + side minus top-y just on the − side).
top_dI: same for SH-DC luminance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

C0 = 0.28209479177387814


def score_ply(path: Path, grid: int = 5, stride: float = 0.5, tile_span: float = 1.0) -> dict:
    ply = PlyData.read(str(path))
    v = ply["vertex"].data
    x = np.asarray(v["x"], dtype=np.float64)
    y = np.asarray(v["y"], dtype=np.float64)
    z = np.asarray(v["z"], dtype=np.float64)
    op = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float64)))
    dc = np.stack([np.asarray(v[f"f_dc_{i}"], dtype=np.float64) for i in range(3)], axis=1)
    lum = (0.5 + C0 * dc).clip(0, 1)
    lum = 0.2126 * lum[:, 0] + 0.7152 * lum[:, 1] + 0.0722 * lum[:, 2]

    extent = (grid - 1) * stride + tile_span
    xmin = -0.5 * tile_span
    zmin = -(grid - 1) * stride - 0.5 * tile_span
    bins = int(round(extent / tile_span * 64))  # ~1 voxel
    m = (op > 0.3) & (x >= xmin) & (x < xmin + extent) & (z >= zmin) & (z < zmin + extent)
    x, y, z, lum = x[m], y[m], z[m], lum[m]
    xb = np.clip(((x - xmin) / extent * bins).astype(np.int32), 0, bins - 1)
    zb = np.clip(((z - zmin) / extent * bins).astype(np.int32), 0, bins - 1)

    H = np.full((bins, bins), np.nan)
    L = np.full((bins, bins), np.nan)
    key = zb.astype(np.int64) * bins + xb
    order = np.argsort(key, kind="mergesort")
    keys, counts = np.unique(key[order], return_counts=True)
    ys = y[order]
    ls = lum[order]
    start = 0
    for k, c in zip(keys, counts):
        if c >= 3:
            sl = slice(start, start + int(c))
            yy = ys[sl]
            thr = np.percentile(yy, 80)
            top = yy >= thr
            H[int(k) // bins, int(k) % bins] = np.percentile(yy, 90)
            L[int(k) // bins, int(k) % bins] = np.mean(ls[sl][top]) if top.any() else np.mean(ls[sl])
        start += int(c)

    bps = bins / extent
    half = max(1, int(round(2.0 / 64.0 * tile_span * bps)))  # ±2 voxels

    def jump(center_unit: float, axis: str) -> tuple[float, float]:
        origin = xmin if axis == "x" else zmin
        p = int(round((center_unit - origin) * bps))
        lo = slice(max(0, p - half - half), max(0, p - half))
        hi = slice(min(bins, p + half), min(bins, p + half + half))
        margin = int(0.25 * tile_span * bps)
        if axis == "x":
            h0, h1 = H[margin:-margin, lo], H[margin:-margin, hi]
            l0, l1 = L[margin:-margin, lo], L[margin:-margin, hi]
        else:
            h0, h1 = H[lo, margin:-margin], H[hi, margin:-margin]
            l0, l1 = L[lo, margin:-margin], L[hi, margin:-margin]
        both_h = ~(np.isnan(h0) | np.isnan(h1))
        both_l = ~(np.isnan(l0) | np.isnan(l1))
        dh = (h1 - h0)[both_h]
        dl = (l1 - l0)[both_l]
        return (
            float(np.sqrt(np.mean(dh ** 2))) if dh.size else float("nan"),
            float(np.sqrt(np.mean(dl ** 2))) if dl.size else float("nan"),
        )

    hx_s, hz_s, cx_s, cz_s = [], [], [], []
    for i in range(grid - 1):
        hx, cx = jump((i + 0.5) * stride, "x")
        hz, cz = jump(-(i + 0.5) * stride, "z")
        hx_s.append(hx)
        hz_s.append(hz)
        cx_s.append(cx)
        cz_s.append(cz)
    return {
        "h_rms": float(np.nanmean(hx_s + hz_s)),
        "top_dI": float(np.nanmean(cx_s + cz_s)),
        "h_rms_x": float(np.nanmean(hx_s)),
        "h_rms_z": float(np.nanmean(hz_s)),
        "top_dI_x": float(np.nanmean(cx_s)),
        "top_dI_z": float(np.nanmean(cz_s)),
        "n": int(m.sum()),
        "bins": bins,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--stride", type=float, default=0.5, help="sampling-lattice stride in tile units")
    args = ap.parse_args()
    for raw in args.runs:
        run = Path(raw)
        if not run.is_absolute():
            run = _ROOT / run
        ply = run / "gaussians_scene.ply" if run.is_dir() else run
        s = score_ply(ply, grid=args.grid, stride=args.stride)
        name = ply.parent.name if ply.name.endswith(".ply") else ply.name
        print(
            f"{name}  h_rms={s['h_rms']:.4f} (x={s['h_rms_x']:.4f} z={s['h_rms_z']:.4f})  "
            f"top_dI={s['top_dI']:.4f} (x={s['top_dI_x']:.4f} z={s['top_dI_z']:.4f})  n={s['n']}"
        )


if __name__ == "__main__":
    main()
