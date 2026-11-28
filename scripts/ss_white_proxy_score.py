#!/usr/bin/env python3
"""SS-level seed tournament using white-proxy from offline correlation.

Proxy (from diag_ss_white_correlation): higher n_occ / n_small → higher board_white.
Score a coords tensor as sum over non-corner boards of (n_occ + 10*n_small).

Usage (after SS-only sample, or on existing runs):
  python scripts/ss_white_proxy_score.py --run outputs/aw_daycity_four_thin_seed42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def board_mask(xyz, ix, iy, stride=32.0, size=64.0):
    x0, x1 = ix * stride, ix * stride + size
    y0, y1 = iy * stride, iy * stride + size
    return (
        (xyz[:, 0] >= x0) & (xyz[:, 0] < x1)
        & (xyz[:, 1] >= y0) & (xyz[:, 1] < y1)
    )


def n_small_components(xyz: np.ndarray, thr: int = 50) -> tuple[int, int]:
    if len(xyz) == 0:
        return 0, 0
    keys = {(int(x), int(y), int(z)) for x, y, z in xyz[:, :3].astype(np.int64)}
    neigh = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    seen = set()
    n_occ = len(keys)
    n_small = 0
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
        if n < thr:
            n_small += 1
    return n_occ, n_small


def score_coords(coords: torch.Tensor | np.ndarray, grid: int = 5) -> dict:
    if isinstance(coords, torch.Tensor):
        xyz = coords[:, 1:].detach().cpu().numpy().astype(np.float64)
    else:
        xyz = np.asarray(coords, dtype=np.float64)
        if xyz.shape[1] == 4:
            xyz = xyz[:, 1:]
    # Skip pure corner boards (anchors): (0,0),(g-1,0),(0,g-1),(g-1,g-1)
    corners = {(0, 0), (grid - 1, 0), (0, grid - 1), (grid - 1, grid - 1)}
    total = 0.0
    detail = []
    for iy in range(grid):
        for ix in range(grid):
            if (ix, iy) in corners:
                continue
            m = board_mask(xyz, ix, iy)
            n_occ, n_small = n_small_components(xyz[m])
            s = float(n_occ + 10 * n_small)
            total += s
            detail.append({"ix": ix, "iy": iy, "n_occ": n_occ, "n_small": n_small, "score": s})
    return {"proxy_score": total, "boards": detail, "n_vox": int(len(xyz))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = []
    for raw in args.run:
        run = Path(raw)
        c = torch.load(run / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
        sc = score_coords(c)
        sc["run"] = run.name
        rows.append(sc)
        print(f"{run.name}: proxy={sc['proxy_score']:.0f} n_vox={sc['n_vox']}")
    rows.sort(key=lambda r: r["proxy_score"])
    print("\nrank (lower proxy better):")
    for i, r in enumerate(rows):
        print(f"  {i+1}. {r['run']}  {r['proxy_score']:.0f}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
