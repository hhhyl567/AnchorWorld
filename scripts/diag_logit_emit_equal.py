"""Compare logit_blend tile vs overlap emit: are fused gaussians identical?

Loads two scene PLYs (or win_* mesh.ply pairs) and reports xyz / f_dc diffs
on a shared voxel grid approximated by binning planar (x,z) + height y.

Also compares render top-view seam gradient ratio if PNGs exist.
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


def _load(path: Path):
    v = PlyData.read(str(path))["vertex"].data
    x = np.asarray(v["x"], np.float64)
    y = np.asarray(v["y"], np.float64)
    z = np.asarray(v["z"], np.float64)
    dc = np.stack([np.asarray(v[f"f_dc_{i}"], np.float64) for i in range(3)], 1)
    op = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float64)))
    return x, y, z, dc, op


def _raster(x, y, z, dc, op, bins=192, op_min=0.2):
    """Top-surface color / height on a planar grid (nearest high-opacity)."""
    m = op > op_min
    x, y, z, dc = x[m], y[m], z[m], dc[m]
    xmin, xmax = x.min(), x.max()
    zmin, zmax = z.min(), z.max()
    xb = np.clip(((x - xmin) / (xmax - xmin + 1e-9) * bins).astype(int), 0, bins - 1)
    zb = np.clip(((z - zmin) / (zmax - zmin + 1e-9) * bins).astype(int), 0, bins - 1)
    H = np.full((bins, bins), -np.inf)
    C = np.full((bins, bins, 3), np.nan)
    key = zb.astype(np.int64) * bins + xb
    order = np.argsort(key, kind="mergesort")
    keys, counts = np.unique(key[order], return_counts=True)
    ys = y[order]
    dcs = dc[order]
    start = 0
    for k, c in zip(keys, counts):
        sl = slice(start, start + int(c))
        i = int(np.argmax(ys[sl]))
        r, col = divmod(int(k), bins)
        H[r, col] = ys[sl][i]
        C[r, col] = dcs[sl][i]
        start += int(c)
    return H, C, (xmin, xmax, zmin, zmax)


def compare_plys(a: Path, b: Path) -> dict:
    xa, ya, za, dca, opa = _load(a)
    xb, yb, zb, dcb, opb = _load(b)
    Ha, Ca, _ = _raster(xa, ya, za, dca, opa)
    Hb, Cb, _ = _raster(xb, yb, zb, dcb, opb)
    both = np.isfinite(Ha) & np.isfinite(Hb) & np.isfinite(Ca[..., 0]) & np.isfinite(Cb[..., 0])
    dh = Ha[both] - Hb[both]
    dc = Ca[both] - Cb[both]
    return {
        "n_both": int(both.sum()),
        "dy_rms": float(np.sqrt(np.mean(dh ** 2))) if both.any() else float("nan"),
        "dy_mean": float(np.mean(np.abs(dh))) if both.any() else float("nan"),
        "dc_rms": float(np.sqrt(np.mean(dc ** 2))) if both.any() else float("nan"),
        "dc_mean": float(np.mean(np.abs(dc))) if both.any() else float("nan"),
        "na": int(xa.shape[0]),
        "nb": int(xb.shape[0]),
    }


def render_seam_ratio(png: Path, grid: int = 5, stride_frac: float = 0.5 / 3.0) -> dict:
    """Boundary vs interior gradient energy on a top-view PNG.

    Assumes world spans ~3 tile units (5×5 half-overlap). Seams at i*stride.
    """
    from PIL import Image

    im = np.asarray(Image.open(png).convert("L"), dtype=np.float64) / 255.0
    h, w = im.shape
    gy = np.abs(np.diff(im, axis=0))
    gx = np.abs(np.diff(im, axis=1))
    # seam lines in image coords (top view: x→cols, z→rows inverted-ish; use both)
    seam_mask_y = np.zeros_like(gy, dtype=bool)
    seam_mask_x = np.zeros_like(gx, dtype=bool)
    for i in range(1, grid):
        # fraction along extent
        f = (i * 0.5) / 3.0  # stride 0.5 / extent 3
        ry = int(round(f * (h - 1)))
        cx = int(round(f * (w - 1)))
        for d in range(-2, 3):
            if 0 <= ry + d < gy.shape[0]:
                seam_mask_y[ry + d, :] = True
            if 0 <= cx + d < gx.shape[1]:
                seam_mask_x[:, cx + d] = True
    def ratio(g, seam):
        s = g[seam].mean() if seam.any() else float("nan")
        i = g[~seam].mean() if (~seam).any() else float("nan")
        return float(s / i) if i and i > 1e-8 else float("nan"), float(s), float(i)
    ry, sy, iy = ratio(gy, seam_mask_y)
    rx, sx, ix = ratio(gx, seam_mask_x)
    return {"row_seam_ratio": ry, "col_seam_ratio": rx, "row_seam": sy, "row_int": iy, "col_seam": sx, "col_int": ix}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tile", help="logit tile emit scene ply or run dir")
    ap.add_argument("--overlap", help="logit overlap emit scene ply or run dir")
    ap.add_argument("--png", action="append", default=[], help="top-view PNG(s) for gradient ratio")
    args = ap.parse_args()

    def resolve(p):
        path = Path(p)
        if not path.is_absolute():
            path = _ROOT / path
        if path.is_dir():
            path = path / "gaussians_scene.ply"
        return path

    if args.tile and args.overlap:
        s = compare_plys(resolve(args.tile), resolve(args.overlap))
        print(
            f"tile vs overlap emit: n_both={s['n_both']}  "
            f"|Δy|_mean={s['dy_mean']:.5f} rms={s['dy_rms']:.5f}  "
            f"|Δdc|_mean={s['dc_mean']:.5f} rms={s['dc_rms']:.5f}  "
            f"nA={s['na']} nB={s['nb']}"
        )
        if s["dc_rms"] < 1e-4 and s["dy_rms"] < 1e-4:
            print("→ essentially identical after raster; feathering only changes opacity")
        else:
            print("→ NOT identical; emit paths diverge (or rasterization/op threshold)")

    for raw in args.png:
        path = Path(raw)
        if not path.is_absolute():
            path = _ROOT / path
        if path.is_dir():
            path = path / "previews" / "gaussians_scene_top.png"
        r = render_seam_ratio(path)
        print(
            f"{path.parent.parent.name if path.name.endswith('.png') else path.name}: "
            f"row_seam/int={r['row_seam_ratio']:.3f}  col_seam/int={r['col_seam_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()
