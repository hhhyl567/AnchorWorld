#!/usr/bin/env python3
"""Continuity metrics for TopoField runs (沿目标丝网络骨架评测）。

给定 run 的 SS 占据与生成时的 filaments 配置，按地图像素对齐，报告：

- coverage_frac：骨架像素下有 SS 占据的比例；
- n_gaps / max_gap_px：骨架未覆盖段（断口）数量与最长段；
- betti_band / betti_occ：目标带、带内占据的连通分量数（理想相等）；
- chamfer_both：占据列 ↔ 目标带的双向平均距离（地图像素）；
- junction_cov：分叉点邻域覆盖率。

供 ``scripts/eval_world.py`` 调用；也可直接运行。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_filaments_cfg(run: Path) -> dict | None:
    cfg_path = run / "config.json"
    if not cfg_path.exists():
        return None
    cfg = json.loads(cfg_path.read_text())
    fil = cfg.get("filaments")
    if not fil:
        return None
    img = fil["image"]
    if not Path(img).is_absolute():
        cand = _ROOT / img
        img = str(cand if cand.exists() else Path(run) / img)
    return {**fil, "image": img}


def _occupancy_image(
    xyz: np.ndarray,
    *,
    map_w: int,
    map_h: int,
    extent: float,
    flip_y: bool,
    voxel_to_world: float,
) -> np.ndarray:
    """Rasterize unique occupied SS columns onto the map pixel grid."""
    planar = np.unique(xyz[:, :2], axis=0) * voxel_to_world
    frac = np.clip(planar / extent, 0.0, 1.0)
    u = (frac[:, 0] * (map_w - 1)).round().astype(np.int64)
    v = ((1.0 - frac[:, 1]) if flip_y else frac[:, 1]) * (map_h - 1)
    v = v.round().astype(np.int64)
    # Each occupied world column covers a square block on the map; the world is
    # tiled by a fixed number of columns, so the block edge = map edge / n_cols.
    occ = np.zeros((map_h, map_w), dtype=bool)
    occ[v, u] = True
    n_unique = np.unique(xyz[:, 0]).size
    block = max(1, int(round(max(map_w, map_h) / max(n_unique, 1))))
    if block > 1:
        from scipy.ndimage import binary_dilation

        occ = binary_dilation(occ, structure=np.ones((block, block)))
    return occ


def _junction_mask(skeleton: np.ndarray) -> np.ndarray:
    """Skeleton pixels with more than two 8-neighbours (fork points)."""
    from scipy.ndimage import convolve

    kernel = np.ones((3, 3), dtype=np.int32)
    deg = convolve(skeleton.astype(np.int32), kernel, mode="constant") - 1
    return skeleton & (deg > 2)


def continuity_for_run(run: Path, *, occ_tol_px: float = 3.0, gap_border: bool = False) -> dict:
    from scipy.ndimage import binary_dilation, distance_transform_edt, label
    from skimage.morphology import skeletonize

    run = Path(run)
    import torch

    fil = _load_filaments_cfg(run)
    if fil is None:
        return {"error": "run config has no filaments section"}

    coords = torch.load(run / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    xyz = coords[:, 1:].numpy().astype(np.float64)

    map_img = Image.open(fil["image"]).convert("RGB")
    map_arr = np.asarray(map_img, dtype=np.float64) / 255.0
    map_h, map_w = map_arr.shape[:2]

    cfg = json.loads((run / "config.json").read_text())
    window_size = int(cfg["anchorworld"].get("window_size", 64))
    voxel_to_world = float(cfg["anchorworld"].get("voxel_to_world", 1.0 / window_size))
    grid_w = int(cfg["grid"]["w"])
    # planar extent in tile units: world voxel edge * scale factor
    extent_vox = (grid_w - 1) * window_size * float(
        cfg["anchorworld"].get("overlap_ratio", 0.5)
    ) + window_size
    extent = extent_vox * voxel_to_world
    flip_y = bool(fil.get("flip_y", True))

    occ = _occupancy_image(
        xyz,
        map_w=map_w,
        map_h=map_h,
        extent=extent,
        flip_y=flip_y,
        voxel_to_world=voxel_to_world,
    )
    occ_tol = binary_dilation(occ, iterations=max(1, int(round(occ_tol_px))))

    # Combine all filament class bands into one target network.
    from core.topo_field import _resolve_color

    band = np.zeros((map_h, map_w), dtype=bool)
    color_tol = float(fil.get("color_tol", 0.25))
    for cls in fil["classes"]:
        target = _resolve_color(cls.get("color", "black"))
        dist_c = np.mean(np.abs(map_arr - target[None, None, :]), axis=-1)
        band |= dist_c <= color_tol

    skeleton = skeletonize(band)
    skel_px = int(skeleton.sum())
    covered = skeleton & occ_tol
    coverage = float(covered.sum() / max(skel_px, 1))

    # Gaps: connected uncovered-skeleton components.
    uncovered = skeleton & ~occ_tol
    gap_labels, n_gaps_all = label(uncovered, structure=np.ones((3, 3), dtype=int))
    gap_sizes = np.bincount(gap_labels.ravel())[1:] if n_gaps_all else np.array([], dtype=np.int64)
    if not gap_border:
        border_ids = np.unique(
            np.concatenate([gap_labels[0, :], gap_labels[-1, :], gap_labels[:, 0], gap_labels[:, -1]])
        )
        border_ids = border_ids[border_ids != 0]
        interior = np.ones(n_gaps_all, dtype=bool)
        interior[border_ids - 1] = False
        gap_sizes = gap_sizes[interior]
    n_gaps = int(len(gap_sizes))
    max_gap = int(gap_sizes.max()) if n_gaps else 0

    # Betti: target band components vs occupied (within band) components.
    _, betti_band = label(band, structure=np.ones((3, 3), dtype=int))
    _, betti_occ = label(band & occ_tol, structure=np.ones((3, 3), dtype=int))

    # Symmetric Chamfer (map pixels), sampled to bound cost.
    rng = np.random.default_rng(0)

    def _sample(pts: np.ndarray, n: int = 20000) -> np.ndarray:
        return pts if len(pts) <= n else pts[rng.choice(len(pts), n, replace=False)]

    band_pts = np.argwhere(band)[:, ::-1].astype(np.float64)  # (x,y)
    occ_pts = np.argwhere(occ)[:, ::-1].astype(np.float64)
    chamfer = float("nan")
    if len(band_pts) and len(occ_pts):
        d_band = distance_transform_edt(~band)
        d_occ = distance_transform_edt(~occ)
        sp_b, sp_o = _sample(band_pts), _sample(occ_pts)
        chamfer = float(
            d_occ[sp_b[:, 1].astype(int), sp_b[:, 0].astype(int)].mean()
            + d_band[sp_o[:, 1].astype(int), sp_o[:, 0].astype(int)].mean()
        ) / 2.0

    junctions = _junction_mask(skeleton)
    junction_cov = float("nan")
    n_junction = int(junctions.sum())
    if n_junction:
        junction_region = binary_dilation(junctions, iterations=12)
        junction_cov = float((junction_region & occ_tol).sum() / max(junction_region.sum(), 1))

    # 带内占据柱连续性（与 SMC twist 复合得分同一判据、同一平面带场）：
    # 最大 8-连通占据分量 / 带柱总数，以及带内最大空洞（断口长度）。
    band_cont = float("nan")
    band_hole = None
    band_occ_frac = float("nan")
    try:
        from core.topo_compose import band_continuity_ratio
        from core.topo_field import skeleton_distance_weights

        p0 = p1 = int(extent_vox)
        if p0 and p1:
            gx, gy = np.meshgrid(np.arange(p0), np.arange(p1), indexing="ij")
            planar = (
                np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)
                * voxel_to_world
            )
            if float(fil.get("half_width", 0.0)) > 0.0:
                w_map = skeleton_distance_weights(
                    fil["image"],
                    fil["classes"][0].get("color", "black"),
                    planar,
                    extent=extent,
                    flip_y=flip_y,
                    half_width=float(fil["half_width"]),
                    shoulder=float(fil.get("shoulder", 2.0)),
                    color_tol=float(fil.get("color_tol", 0.25)),
                ).reshape(p0, p1)
                from core.topo_compose import grown_column_grid

                geo = (fil.get("geo") or {})
                grown = grown_column_grid(
                    coords.cpu().numpy(), (p0, p1),
                    ground_pct=float(geo.get("ground_pct", 15.0)),
                    smooth_k=int(geo.get("smooth_k", 5)),
                    min_growth=4.0,
                )
                cm = band_continuity_ratio(grown, w_map)
                band_cont = cm["cont_ratio"]
                band_hole = cm["largest_hole"]
                band_occ_frac = cm["occ_frac"]
    except Exception as e:  # 度量失败不影响主指标
        print(f"[topo_continuity] band_cont metric failed: {e}")

    return {
        "coverage_frac": coverage,
        "skel_px": skel_px,
        "n_gaps": n_gaps,
        "max_gap_px": max_gap,
        "betti_band": int(betti_band),
        "betti_occ": int(betti_occ),
        "betti_error": int(betti_occ - betti_band),
        "chamfer_px": chamfer,
        "n_junction": n_junction,
        "junction_cov": junction_cov,
        "occ_cols": int(np.unique(xyz[:, :2], axis=0).shape[0]),
        "planar_extent": float(extent),
        "band_cont_ratio": band_cont,
        "band_largest_hole": band_hole,
        "band_occ_frac": band_occ_frac,
    }


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--occ_tol_px", type=float, default=3.0)
    args = ap.parse_args()
    for raw in args.run:
        run = Path(raw)
        if not run.is_absolute():
            run = _ROOT / run
        m = continuity_for_run(run, occ_tol_px=args.occ_tol_px)
        print(run.name)
        print(json.dumps(m, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _main()
