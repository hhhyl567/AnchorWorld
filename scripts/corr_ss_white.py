#!/usr/bin/env python3
"""Correlate per-board SS geometry with white-hole counts (plan §0).

Uses existing runs that have cache/world_coords.pt + top preview.
Reports Spearman rank correlation of board features vs board_white.

Usage:
  python scripts/corr_ss_white.py \\
    --glob 'outputs/aw_daycity_four_*_seed*' \\
    --jsonl outputs/corr_ss_white.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _board_boxes(grid: int = 5, world=(192, 192), size: int = 64, stride: int = 32):
    """Exclusive-ish board boxes in voxel planar coords for a 5×5 half-overlap grid."""
    sx, sy = world
    boxes = []
    for iy in range(grid):
        for ix in range(grid):
            x0 = ix * stride
            y0 = iy * stride
            x1 = min(x0 + size, sx)
            y1 = min(y0 + size, sy)
            # exclusive tile approx: for interior, use stride×stride core
            cx0 = ix * stride
            cy0 = iy * stride
            cx1 = min(cx0 + stride, sx) if ix < grid - 1 else sx
            cy1 = min(cy0 + stride, sy) if iy < grid - 1 else sy
            if ix == grid - 1:
                cx0 = sx - stride
                cx1 = sx
            if iy == grid - 1:
                cy0 = sy - stride
                cy1 = sy
            boxes.append((ix, iy, cx0, cx1, cy0, cy1))
    return boxes


def _connected_components_2d(occ: np.ndarray) -> tuple[int, np.ndarray]:
    """Label 2D binary occupancy; return (n_components, sizes)."""
    from scipy import ndimage

    lab, n = ndimage.label(occ)
    if n == 0:
        return 0, np.zeros(0, dtype=np.int64)
    sizes = np.bincount(lab.ravel())[1:]
    return int(n), sizes.astype(np.int64)


def _board_ss_features(xyz: np.ndarray, x0, x1, y0, y1) -> dict:
    m = (xyz[:, 0] >= x0) & (xyz[:, 0] < x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] < y1)
    pts = xyz[m]
    n = int(len(pts))
    if n == 0:
        return {
            "n_occ": 0,
            "n_cols": 0,
            "median_span": 0.0,
            "thick_frac": 0.0,
            "n_cc": 0,
            "small_cc_frac": 0.0,
            "mean_cc_size": 0.0,
            "max_cc_size": 0,
            "col_fill": 0.0,
            "z_std": 0.0,
        }
    # planar columns
    key = pts[:, 0].astype(np.int64) * 100_000 + pts[:, 1].astype(np.int64)
    uniq, st = np.unique(np.sort(key), return_index=True)
    # spans
    order = np.argsort(key)
    ks, zs = key[order], pts[order, 2]
    uniq, st = np.unique(ks, return_index=True)
    spans = []
    for j, s in enumerate(st):
        e = st[j + 1] if j + 1 < len(st) else len(ks)
        u = np.unique(zs[s:e])
        spans.append(float(u.max() - u.min() + 1))
    spans = np.asarray(spans, dtype=np.float64)
    # 2D footprint connectivity (project to x,y)
    xs = (pts[:, 0] - x0).astype(np.int64)
    ys = (pts[:, 1] - y0).astype(np.int64)
    w = max(int(x1 - x0), 1)
    h = max(int(y1 - y0), 1)
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    occ2 = np.zeros((h, w), dtype=bool)
    occ2[ys, xs] = True
    n_cc, sizes = _connected_components_2d(occ2)
    small = (sizes < 50).sum() if len(sizes) else 0
    area = max(w * h, 1)
    return {
        "n_occ": n,
        "n_cols": int(len(spans)),
        "median_span": float(np.median(spans)),
        "thick_frac": float((spans > 24).mean()) if len(spans) else 0.0,
        "n_cc": n_cc,
        "small_cc_frac": float(small / max(n_cc, 1)),
        "mean_cc_size": float(sizes.mean()) if len(sizes) else 0.0,
        "max_cc_size": int(sizes.max()) if len(sizes) else 0,
        "col_fill": float(len(spans) / area),
        "z_std": float(pts[:, 2].std()),
    }


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 5 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    r, p = stats.spearmanr(x, y)
    return float(r), float(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glob", default="outputs/aw_daycity_four_*")
    ap.add_argument("--jsonl", default="outputs/corr_ss_white.jsonl")
    ap.add_argument("--grid", type=int, default=5)
    args = ap.parse_args()

    from scripts.eval_world import eval_run, _mask_board_counts
    from scripts.diag_white_holes import _white_mask

    runs = sorted(Path(_ROOT).glob(args.glob))
    runs = [p for p in runs if p.is_dir() and (p / "cache" / "world_coords.pt").exists()]
    # Prefer runs with top preview for white heatmaps
    runs = [p for p in runs if (p / "previews" / "gaussians_scene_top.png").exists()]
    print(f"[corr] {len(runs)} runs")

    feat_names = [
        "n_occ", "n_cols", "median_span", "thick_frac", "n_cc",
        "small_cc_frac", "mean_cc_size", "max_cc_size", "col_fill", "z_std",
    ]
    rows = []
    for run in runs:
        try:
            r = eval_run(run)
        except Exception as e:
            print(f"[corr] skip {run.name}: {e}")
            continue
        boards = (r.get("holes") or {}).get("board_white")
        if not boards:
            continue
        xyz = torch.load(run / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
        xyz = xyz[:, 1:].numpy().astype(np.float64)
        for ix, iy, x0, x1, y0, y1 in _board_boxes(grid=args.grid):
            feat = _board_ss_features(xyz, x0, x1, y0, y1)
            white = int(boards[iy][ix])
            rows.append({"run": run.name, "ix": ix, "iy": iy, "white": white, **feat})

    print(f"[corr] {len(rows)} boards")
    if len(rows) < 10:
        raise SystemExit("too few boards")

    whites = np.array([r["white"] for r in rows], dtype=np.float64)
    print(f"[corr] white: mean={whites.mean():.1f} med={np.median(whites):.1f} "
          f"p90={np.percentile(whites, 90):.1f} max={whites.max():.0f}")

    corrs = {}
    print(f"{'feature':20s}  spearman     p      |r|>0.3?")
    for name in feat_names:
        x = np.array([r[name] for r in rows], dtype=np.float64)
        rho, p = _spearman(x, whites)
        corrs[name] = {"rho": rho, "p": p}
        flag = "YES" if abs(rho) >= 0.3 and p == p and p < 0.05 else ""
        print(f"{name:20s}  {rho:+.3f}   {p:.2e}  {flag}")

    # Also correlate run-level aggregates with run white_interior
    by_run: dict[str, list] = {}
    for r in rows:
        by_run.setdefault(r["run"], []).append(r)
    run_rows = []
    for name, brs in by_run.items():
        run_white = sum(b["white"] for b in brs)
        run_rows.append({
            "run": name,
            "white": run_white,
            "mean_small_cc": float(np.mean([b["small_cc_frac"] for b in brs])),
            "mean_n_cc": float(np.mean([b["n_cc"] for b in brs])),
            "mean_n_occ": float(np.mean([b["n_occ"] for b in brs])),
            "sum_small_proxy": float(np.mean([b["n_cc"] * b["small_cc_frac"] for b in brs])),
            "mid_n_occ": float(np.mean([
                b["n_occ"] for b in brs if 1 <= b["ix"] <= 3 and 1 <= b["iy"] <= 3
            ])),
        })
    print("\n[corr] run-level:")
    rw = np.array([r["white"] for r in run_rows], dtype=np.float64)
    for name in ["mean_small_cc", "mean_n_cc", "mean_n_occ", "sum_small_proxy", "mid_n_occ"]:
        x = np.array([r[name] for r in run_rows], dtype=np.float64)
        rho, p = _spearman(x, rw)
        print(f"  {name:20s}  {rho:+.3f}   p={p:.3f}  (n={len(run_rows)})")

    out = Path(args.jsonl)
    if not out.is_absolute():
        out = _ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write(json.dumps({"corrs": corrs, "n_boards": len(rows), "n_runs": len(run_rows)}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
