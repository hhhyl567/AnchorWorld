#!/usr/bin/env python3
"""Offline: board-level SS geometry features vs board_white correlation (CPU).

Avoids full eval_run / PLY — only world_coords.pt + top preview PNG.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _board_voxel_mask(xyz: np.ndarray, ix: int, iy: int, *, stride: float = 32.0, size: float = 64.0):
    x0, x1 = ix * stride, ix * stride + size
    y0, y1 = iy * stride, iy * stride + size
    return (
        (xyz[:, 0] >= x0)
        & (xyz[:, 0] < x1)
        & (xyz[:, 1] >= y0)
        & (xyz[:, 1] < y1)
    )


def _connected_components_count(xyz: np.ndarray) -> tuple[int, int, float]:
    if len(xyz) == 0:
        return 0, 0, 0.0
    keys = {(int(x), int(y), int(z)) for x, y, z in xyz[:, :3].astype(np.int64)}
    neigh = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    seen: set[tuple[int, int, int]] = set()
    sizes: list[int] = []
    for start in keys:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        n = 0
        while stack:
            c = stack.pop()
            n += 1
            for d in neigh:
                nb = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
                if nb in keys and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        sizes.append(n)
    n_comp = len(sizes)
    n_small = sum(1 for s in sizes if s < 50)
    small_vox = sum(s for s in sizes if s < 50)
    return n_comp, n_small, float(small_vox / max(len(keys), 1))


def _board_features(xyz: np.ndarray) -> dict:
    if len(xyz) == 0:
        return {
            "n_occ": 0,
            "n_comp": 0,
            "n_small": 0,
            "small_frac": 0.0,
            "z_span_med": 0.0,
            "z_span_p90": 0.0,
            "xy_spread": 0.0,
            "density": 0.0,
        }
    n_occ = int(len(xyz))
    n_comp, n_small, small_frac = _connected_components_count(xyz)
    key = xyz[:, 0].astype(np.int64) * 100_000 + xyz[:, 1].astype(np.int64)
    spans = []
    for k in np.unique(key):
        zz = xyz[key == k, 2]
        spans.append(float(zz.max() - zz.min() + 1))
    spans_a = np.asarray(spans, dtype=np.float64) if spans else np.array([0.0])
    xy = xyz[:, :2]
    xy_spread = float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)) + 1e-6)
    bbox = float(np.prod(np.maximum(xyz.max(axis=0) - xyz.min(axis=0) + 1, 1)))
    return {
        "n_occ": n_occ,
        "n_comp": n_comp,
        "n_small": n_small,
        "small_frac": small_frac,
        "z_span_med": float(np.median(spans_a)),
        "z_span_p90": float(np.percentile(spans_a, 90)),
        "xy_spread": xy_spread,
        "density": float(n_occ / max(bbox, 1.0)),
    }


def analyze_run(run: Path, grid: int = 5) -> list[dict]:
    from scripts.eval_world import _load_coords, _white_holes

    run = Path(run)
    png = run / "previews" / "gaussians_scene_top.png"
    if not png.exists() or not (run / "cache" / "world_coords.pt").exists():
        print(f"SKIP {run.name}: missing coords or top png")
        return []
    holes = _white_holes(run, png)
    boards = holes.get("board_white") or []
    xyz = _load_coords(run)
    rows = []
    for iy in range(grid):
        for ix in range(grid):
            m = _board_voxel_mask(xyz, ix, iy)
            feat = _board_features(xyz[m])
            feat["ix"] = ix
            feat["iy"] = iy
            feat["white"] = int(boards[iy][ix]) if boards else 0
            feat["run"] = run.name
            rows.append(feat)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--jsonl", default="outputs/diag_ss_white_corr.jsonl")
    args = ap.parse_args()

    all_rows: list[dict] = []
    for raw in args.run:
        print(f"... {Path(raw).name}", flush=True)
        rows = analyze_run(raw)
        all_rows.extend(rows)
        if rows:
            print(
                f"  boards={len(rows)} white_sum={sum(r['white'] for r in rows)}",
                flush=True,
            )

    out = Path(args.jsonl)
    if not out.is_absolute():
        out = _ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    if not all_rows:
        print("no rows")
        return

    feat_keys = [
        "n_occ",
        "n_comp",
        "n_small",
        "small_frac",
        "z_span_med",
        "z_span_p90",
        "xy_spread",
        "density",
    ]
    white = np.array([r["white"] for r in all_rows], dtype=np.float64)
    print(
        f"\nN={len(all_rows)} boards  white mean={white.mean():.1f}  "
        f"nonzero={(white > 0).mean():.2%}"
    )
    print(f"{'feature':14s}  spearman  p-value  (vs board_white)")
    ranked = []
    for k in feat_keys:
        x = np.array([r[k] for r in all_rows], dtype=np.float64)
        if np.std(x) < 1e-12 or np.std(white) < 1e-12:
            rho, p = float("nan"), float("nan")
        else:
            rho, p = stats.spearmanr(x, white)
        ranked.append((abs(rho) if rho == rho else -1.0, k, rho, p))
        print(f"{k:14s}  {rho:+.3f}    {p:.3e}")
    ranked.sort(reverse=True)
    print("\nTop by |ρ|:")
    for _, k, rho, p in ranked[:5]:
        print(f"  {k}: ρ={rho:+.3f} p={p:.2e}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
