"""Cap the height of a band concept so its top surface is level.

Per band-core column the surface top is the p85 height of opaque Gaussians;
the cap is a local median of those tops (so terrain slopes survive) plus a
margin. Band Gaussians whose band
weight is >= --w-min and that rise above the cap are removed. Environment
Gaussians (band weight < --w-min) are untouched.

Usage: python flatten_band_height.py <run> [--ply gaussians_scene_harm.ply] [--out gaussians_scene_flat.ply]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.ndimage import generic_filter

SMW = Path("/root/gpufree-data/StyleMorphWorld")
sys.path.insert(0, str(SMW))
sys.path.insert(0, str(SMW / "scripts"))
import render_tile_previews as rtp  # noqa: E402
import repair_band_ring as rbr  # noqa: E402
from core.topo_field import skeleton_distance_weights  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--ply", default="gaussians_scene_harm.ply")
ap.add_argument("--out", default="gaussians_scene_flat.ply")
ap.add_argument("--core-w", type=float, default=0.6)
ap.add_argument("--w-min", type=float, default=0.4)
ap.add_argument("--top-pct", type=float, default=85.0)
ap.add_argument("--margin", type=float, default=0.006)
ap.add_argument("--radius", type=int, default=8, help="local reference window half-size, in voxels")
args = ap.parse_args()

run = Path(args.run)
cfg = json.loads((run / "config.json").read_text())
fil = cfg["filaments"]
ply_path = str(run / args.ply)
ply = PlyData.read(ply_path)
v = ply["vertex"].data
xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
up = 1.0 if rtp.resolve_world_y_up(ply_path, None) else -1.0
gm = rbr.derive_grid(run, cfg, xyz)
W, H, vpu = gm["W"], gm["H"], gm["vpu"]
gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
planar = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1).astype(np.float64) / vpu
wmap = skeleton_distance_weights(
    fil["image"], fil["classes"][0].get("color", "black"), planar,
    extent=W / vpu, flip_y=gm["flip"], half_width=float(fil["half_width"]),
    shoulder=float(fil.get("shoulder", 2.0)), color_tol=float(fil.get("color_tol", 0.25)),
    width_from_ink=bool(fil.get("width_from_ink", False)), width_scale=float(fil.get("width_scale", 1.0)),
    min_half_width=float(fil.get("min_half_width", 0.0)),
).reshape(W, H) ** float(fil.get("w_power", 1.0))
vx = np.clip(np.rint((xyz[:, 0] - gm["x0"]) * vpu).astype(int), 0, W - 1)
if gm["flip"]:
    vy = np.clip(np.rint((gm["z1"] - xyz[:, 2]) * vpu).astype(int), 0, H - 1)
else:
    vy = np.clip(np.rint((xyz[:, 2] - gm["z0"]) * vpu).astype(int), 0, H - 1)
w = wmap[vx, vy]
h = up * xyz[:, 1]
opa = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float64)))

core = np.where((w >= args.core_w) & (opa > 0.5))[0]
col = vx[core] * H + vy[core]
order = np.argsort(col, kind="stable")
col_s, h_s = col[order], h[core][order]
uniq, start = np.unique(col_s, return_index=True)
segs = np.split(h_s, start[1:])
keep_col = np.array([s.size >= 4 for s in segs])
tops = np.array([np.percentile(s, args.top_pct) for s, k in zip(segs, keep_col) if k])
grid = np.full(W * H, np.nan)
grid[uniq[keep_col]] = tops
grid = generic_filter(grid.reshape(W, H), np.nanmedian, size=2 * args.radius + 1, mode="constant", cval=np.nan)
grid = np.where(np.isnan(grid), float(np.median(tops)), grid)
cap = grid[vx, vy] + args.margin
drop = (w >= args.w_min) & (h > cap)
dev = tops - grid.reshape(-1)[uniq[keep_col]]
print(f"columns {tops.size}  top-minus-local p10/p50/p90 {np.percentile(dev, 10):.4f}/{np.median(dev):.4f}/{np.percentile(dev, 90):.4f}  "
      f"drop {int(drop.sum())} of {len(v)} ({100 * drop.mean():.2f}%)", flush=True)
PlyData([PlyElement.describe(v[~drop], "vertex")], text=False).write(str(run / args.out))
meta = run / "gaussians_scene_meta.json"
print("WROTE", run / args.out, "meta", meta.exists(), flush=True)
