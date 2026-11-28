#!/usr/bin/env python3
"""Filament carve & pave（training-free，真正刻出拓扑）。

L1.5 的纯重着色只给森林冠层大 Gaussian 染色，灰被大 splat 糊成软斑，刻不出
路网。本脚本两步：

1. **carve**：按颜色解析目标带 → 骨架 → 平面距离（换成 tile 单位），删除
   ``dist < carve_half`` 内的**所有原 Gaussian**（含穿过该带的树木），形成
   一条干净的空地走廊；
2. **pave**：在走廊内按栅格程序化铺设窄而**平**的灰色道路 Gaussian，高度
   对齐从原场景估计的局部地表（+小偏移，避免 z-fight）。

只输出一个新 PLY；再渲染查看。

用法：
  python scripts/carve_pave_filament.py --run outputs/<run> \
      --carve_half 0.045 --pave_step_px 3 --pave_scale 0.008
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_SH_C0 = 0.28209479177387814


def _color_to_sh(rgb) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return (rgb - 0.5) / _SH_C0


def _build_targets(fil: dict):
    """Per-class band masks (map px) + ink colors."""
    from PIL import Image

    from core.topo_field import _resolve_color

    map_arr = np.asarray(Image.open(fil["image"]).convert("RGB")) / 255.0
    h, w = map_arr.shape[:2]
    color_tol = float(fil.get("color_tol", 0.25))
    bands, colors = [], []
    for cls in fil["classes"]:
        target = _resolve_color(cls.get("color", "black"))
        band = np.mean(np.abs(map_arr - target[None, None, :]), axis=-1) <= color_tol
        bands.append(band)
        colors.append(np.asarray(cls.get("appearance", target.tolist()), dtype=np.float64))
    return map_arr, bands, colors


def _ground_image(d, wx, wy, op, extent, map_h, map_w, *, flip_y: bool) -> np.ndarray:
    """Per-map-pixel local ground height (low envelope of opaque gaussians)."""
    px = np.clip((wx / extent) * (map_w - 1), 0, map_w - 1).astype(np.int64)
    frac = wy / extent
    py_frac = (1.0 - frac) if flip_y else frac
    py = np.clip(py_frac * (map_h - 1), 0, map_h - 1).astype(np.int64)
    ground = np.full((map_h, map_w), np.inf, dtype=np.float64)
    sel = (op > 0.4) & (d < 0.02)  # near-ground opaque points
    np.minimum.at(ground, (py[sel], px[sel]), d[sel])
    # Fill empty pixels from neighbours, then smooth lightly.
    from scipy.ndimage import gaussian_filter, grey_dilation

    inf_mask = ~np.isfinite(ground)
    if inf_mask.any():
        dil = grey_dilation(np.where(inf_mask, np.nan, ground), size=25)
        ground = np.where(inf_mask, dil, ground)
    return gaussian_filter(ground, sigma=3.0)


def carve_pave_run(
    run: Path,
    *,
    extent: float,
    carve_half: float,
    pave_step_px: int,
    pave_scale: float,
    pave_height: float,
    suffix: str = "_road",
) -> Path:
    from plyfile import PlyData, PlyElement
    from scipy.ndimage import distance_transform_edt
    from skimage.morphology import skeletonize

    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    fil = cfg["filaments"]
    flip_y = bool(fil.get("flip_y", True))

    _, bands, appearances = _build_targets(fil)
    map_h, map_w = bands[0].shape
    px_per_tile = max(map_h, map_w) / extent

    src = PlyData.read(str(run / "gaussians_scene.ply"))
    v = src["vertex"].data
    x = np.asarray(v["x"], dtype=np.float64)
    y = np.asarray(v["y"], dtype=np.float64)
    z = np.asarray(v["z"], dtype=np.float64)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float64)))
    wx, wy = x + 0.5, 0.5 - z  # planar tile coords

    # Per-class distance-to-skeleton (tile units) at map pixels and at gaussians.
    carve_dist_map = np.full((map_h, map_w), np.inf, dtype=np.float64)
    for band in bands:
        skel = skeletonize(band)
        d_px = distance_transform_edt(~skel)
        d_tile = d_px / px_per_tile
        carve_dist_map = np.minimum(carve_dist_map, d_tile)
    carve_band_map = carve_dist_map < float(carve_half)

    # Ground height reference before carving.
    ground_img = _ground_image(y, wx, wy, opacity, extent, map_h, map_w, flip_y=flip_y)

    # Carve: sample corridor distance at each gaussian's planar location.
    gu = np.clip((wx / extent) * (map_w - 1), 0, map_w - 1)
    gv_frac = (1.0 - wy / extent) if flip_y else wy / extent
    gv = np.clip(gv_frac * (map_h - 1), 0, map_h - 1)
    from scipy.ndimage import map_coordinates

    gdist = map_coordinates(carve_dist_map, [gv, gu], order=1, mode="nearest")
    keep = gdist >= float(carve_half)
    kept = v[keep]
    print(f"[carve] removed {int((~keep).sum())} / {len(v)} gaussians (corridor half={carve_half})")

    # Pave: grid of new flat road splats inside the corridor.
    rows, cols = np.where(carve_band_map)
    sel_pts = (rows % pave_step_px == 0) & (cols % pave_step_px == 0)
    pr, pc = rows[sel_pts], cols[sel_pts]
    g_at = ground_img[pr, pc]
    g_at = np.where(np.isfinite(g_at), g_at, float(np.nanmedian(ground_img)))

    # Map px → planar tile coords.
    pwx = (pc / (map_w - 1)) * extent
    pwf = (1.0 - pr / (map_h - 1)) if flip_y else pr / (map_h - 1)
    pwy = pwf * extent

    n = len(pr)
    new = np.zeros(n, dtype=v.dtype)
    new["x"] = (pwx - 0.5).astype(np.float32)
    new["z"] = (0.5 - pwy).astype(np.float32)
    new["y"] = (g_at + pave_height).astype(np.float32)
    # gray appearance (same color for every splat; per-class not tracked here)
    sh = _color_to_sh(appearances[0])
    new["f_dc_0"] = np.float32(sh[0])
    new["f_dc_1"] = np.float32(sh[1])
    new["f_dc_2"] = np.float32(sh[2])
    new["opacity"] = np.float32(6.0)  # ~0.998
    # flat anisotropic splats: planar scale, thin vertical
    new["scale_0"] = new["scale_2"] = np.float32(np.log(pave_scale))
    new["scale_1"] = np.float32(np.log(pave_scale * 0.35))
    new["rot_0"] = np.float32(1.0)
    print(f"[pave] placed {n} road gaussians (scale={pave_scale})")

    merged = np.concatenate([kept, new], axis=0)
    el = PlyElement.describe(merged, "vertex")
    out_ply = run / f"gaussians_scene{suffix}.ply"
    PlyData([el], byte_order=src.byte_order).write(str(out_ply))
    print(f"[carve_pave] → {out_ply}  total gaussians={len(merged)}")
    return out_ply


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--extent", type=float, default=3.0)
    ap.add_argument("--carve_half", type=float, default=0.045)
    ap.add_argument("--pave_step_px", type=int, default=3)
    ap.add_argument("--pave_scale", type=float, default=0.008)
    ap.add_argument("--pave_height", type=float, default=0.004)
    ap.add_argument("--suffix", default="_road")
    args = ap.parse_args()
    run = Path(args.run)
    if not run.is_absolute():
        run = _ROOT / run
    carve_pave_run(
        run,
        extent=args.extent,
        carve_half=args.carve_half,
        pave_step_px=args.pave_step_px,
        pave_scale=args.pave_scale,
        pave_height=args.pave_height,
        suffix=args.suffix,
    )


if __name__ == "__main__":
    main()
