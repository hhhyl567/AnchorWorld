#!/usr/bin/env python3
"""Per-window edge-band occupancy and SLAT feature norms (axis-0 vs axis-1).

Tests the §0.22 hypothesis: planar axis 1 (voxel y / grid iy) has an anomalous
local-low edge (j≈0) while the high edge (j≈63) and axis 0 do not.

Usage:
  python scripts/diag_window_edge_stats.py \\
    outputs/anchorworld_5x5_diagonal_daycity_forest_ot_s80_clean_seed42 \\
    [--band 4] [--size 64]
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

from core.anchorworld.window_grid import build_overlapping_windows, world_size_for_grid
from core.anchorworld.window_morph import build_window_plan


def _load_run(run: Path):
    cfg_path = run / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    aw = cfg.get("anchorworld", {})
    grid = cfg.get("grid", {})
    w = int(grid.get("w", 5))
    h = int(grid.get("h", 5))
    window_size = int(aw.get("window_size", 64))
    overlap = float(aw.get("overlap_ratio", 0.5))

    plan_path = run / "debug" / "anchorworld_plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        world = tuple(plan.get("world_voxel") or plan.get("world_size") or (192, 192, 64))
        # rebuild windows from world
        windows = build_overlapping_windows(world, window_size=window_size, overlap_ratio=overlap)
    else:
        world, windows = build_window_plan(w, h, window_size=window_size, overlap_ratio=overlap)

    coords = torch.load(run / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    xyz = coords[:, 1:].long().numpy()
    feats = None
    slat_path = run / "cache" / "world_slat.pt"
    if slat_path.exists():
        slat = torch.load(slat_path, map_location="cpu", weights_only=True)
        if isinstance(slat, dict) and "feats" in slat:
            feats = slat["feats"].float().numpy()
        elif hasattr(slat, "feats"):
            feats = slat.feats.float().cpu().numpy()
    return windows, xyz, feats, world


def _edge_mask(local: np.ndarray, axis: int, size: int, band: int, side: str) -> np.ndarray:
    j = local[:, axis]
    if side == "lo":
        return (j >= 0) & (j < band)
    return (j >= size - band) & (j < size)


def summarize(windows, xyz, feats, size: int, band: int) -> dict:
    rows = []
    for win in windows:
        o = np.asarray(win.origin, dtype=np.int64)
        e = o + size
        m = (
            (xyz[:, 0] >= o[0])
            & (xyz[:, 0] < e[0])
            & (xyz[:, 1] >= o[1])
            & (xyz[:, 1] < e[1])
            & (xyz[:, 2] >= o[2])
            & (xyz[:, 2] < e[2])
        )
        if not np.any(m):
            continue
        local = xyz[m] - o
        n_win = int(m.sum())
        # volume of edge band strip (planar edges × full height)
        vol_edge = band * size * size  # one planar edge face, full other planar × height
        rec = {
            "ix": int(win.grid_index[0]),
            "iy": int(win.grid_index[1]),
            "n": n_win,
        }
        for axis, name in [(0, "ax0"), (1, "ax1")]:
            for side in ("lo", "hi"):
                em = _edge_mask(local, axis, size, band, side)
                dens = float(em.sum()) / float(vol_edge)
                key = f"{name}_{side}"
                rec[f"{key}_n"] = int(em.sum())
                rec[f"{key}_dens"] = dens
                if feats is not None and em.any():
                    fn = np.linalg.norm(feats[m][em], axis=1)
                    rec[f"{key}_fnorm"] = float(fn.mean())
                else:
                    rec[f"{key}_fnorm"] = float("nan")
        rows.append(rec)

    def agg(key_lo, key_hi):
        lo = np.array([r[key_lo] for r in rows], dtype=np.float64)
        hi = np.array([r[key_hi] for r in rows], dtype=np.float64)
        ratio = lo / np.maximum(hi, 1e-12)
        return {
            "lo_mean": float(np.nanmean(lo)),
            "hi_mean": float(np.nanmean(hi)),
            "lo_hi_ratio_mean": float(np.nanmean(ratio)),
            "lo_hi_ratio_med": float(np.nanmedian(ratio)),
        }

    summary = {
        "n_windows": len(rows),
        "band": band,
        "size": size,
        "ax0_dens": agg("ax0_lo_dens", "ax0_hi_dens"),
        "ax1_dens": agg("ax1_lo_dens", "ax1_hi_dens"),
        "ax0_fnorm": agg("ax0_lo_fnorm", "ax0_hi_fnorm"),
        "ax1_fnorm": agg("ax1_lo_fnorm", "ax1_hi_fnorm"),
    }
    return {"summary": summary, "per_window": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--band", type=int, default=4)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--json_out", type=str, default=None)
    args = ap.parse_args()

    all_out = {}
    for raw in args.runs:
        run = Path(raw)
        if not run.is_absolute():
            run = _ROOT / run
        windows, xyz, feats, world = _load_run(run)
        print(f"\n=== {run.name}  world={world} N={len(xyz)} feats={'yes' if feats is not None else 'no'} ===")
        out = summarize(windows, xyz, feats, size=args.size, band=args.band)
        s = out["summary"]
        for ax in ("ax0", "ax1"):
            d = s[f"{ax}_dens"]
            f = s[f"{ax}_fnorm"]
            print(
                f"  {ax} dens  lo={d['lo_mean']:.5f} hi={d['hi_mean']:.5f} "
                f"lo/hi={d['lo_hi_ratio_mean']:.3f} (med {d['lo_hi_ratio_med']:.3f})"
            )
            print(
                f"  {ax} fnorm lo={f['lo_mean']:.4f} hi={f['hi_mean']:.4f} "
                f"lo/hi={f['lo_hi_ratio_mean']:.3f} (med {f['lo_hi_ratio_med']:.3f})"
            )
        all_out[run.name] = out

    if args.json_out:
        path = Path(args.json_out)
        if not path.is_absolute():
            path = _ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        # drop per_window for compactness unless single run
        slim = {k: {"summary": v["summary"]} for k, v in all_out.items()}
        path.write_text(json.dumps(slim, indent=2))
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
