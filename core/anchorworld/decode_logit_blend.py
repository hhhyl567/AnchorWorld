"""Fuse overlapping GS-decoder logits, then emit Gaussians.

The 32 Gaussians of a voxel are fixed slots (shared Hammersley offset).
Context only changes the linear head logits. Averaging those logits with a
distance-to-window-center weight, then calling ``to_representation``, blends
geometry *before* ``tanh``.

``emit_mode``:
  - ``tile``: exclusive 64 boards (hard seams; §0.18)
  - ``overlap`` (default): each half-overlap window re-emits fused logits in
    its local ``[0,64)``, then soft-Voronoi opacity feather — same fused
    features everywhere, seams can cross-fade like ``decode_mode=overlap``.
"""

from __future__ import annotations

import gc
import json
import os
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from core.anchorworld.window_grid import WindowSpec
from core.anchorworld.world_multidiffusion import (
    _coords_in_window,
    _crossfade_opacity_logits,
    _soft_voronoi_planar_weights,
    exclusive_decode_aabb,
)


_SH_C0 = 0.28209479177387814


def gaussian_luma(vertices: np.ndarray) -> np.ndarray:
    """Approximate linear luminance from spherical-harmonic DC coefficients."""
    dc = np.stack(
        [
            np.asarray(vertices["f_dc_0"], dtype=np.float64),
            np.asarray(vertices["f_dc_1"], dtype=np.float64),
            np.asarray(vertices["f_dc_2"], dtype=np.float64),
        ],
        axis=1,
    )
    rgb = np.clip(0.5 + _SH_C0 * dc, 0.0, 1.0)
    return rgb.mean(axis=1)


def drop_detached_underside(
    y: np.ndarray,
    planar_x: np.ndarray,
    planar_z: np.ndarray,
    luma: np.ndarray,
    *,
    grid_w: int,
    grid_h: int,
    stride: float,
    bins: int = 40,
    valley_frac: float = 0.02,
    min_frac: float = 0.02,
    max_frac: float = 0.40,
    max_thick: float = 0.03,
    min_gap: float = 0.012,
    max_luma: float = 0.20,
    skip_corners: bool = False,
) -> tuple[np.ndarray, dict]:
    """Drop a thin dark sheet that sits below a board's main ground with a gap.

    Per board histogram of vertical position. The lowest occupied run is removed
    only when it is separated from the next run, thin, dark, and a minority of
    the board. Continuous dark volumes (tree canopy, building mass) have no gap
    and stay. ``skip_corners`` can spare the four corner boards; leaving it on
    keeps a village/desert underside that reads as a thick side-view step.
    """
    if stride <= 0:
        raise ValueError("stride must be > 0")
    y = np.asarray(y, dtype=np.float64)
    luma = np.asarray(luma, dtype=np.float64)
    keep = np.ones(len(y), dtype=bool)
    if len(y) == 0:
        return keep, {"boards": 0, "dropped": 0}
    ix = np.clip(np.rint(np.asarray(planar_x, dtype=np.float64) / stride), 0, grid_w - 1).astype(np.int64)
    iy = np.clip(np.rint(-np.asarray(planar_z, dtype=np.float64) / stride), 0, grid_h - 1).astype(np.int64)
    n_boards = 0
    n_dropped = 0
    for jy in range(grid_h):
        for jx in range(grid_w):
            if skip_corners and jx in (0, grid_w - 1) and jy in (0, grid_h - 1):
                continue
            sel = np.flatnonzero((ix == jx) & (iy == jy))
            if sel.size < 32:
                continue
            yy = y[sel]
            hist, edges = np.histogram(yy, bins=bins)
            peak = int(hist.max())
            if peak < 8:
                continue
            occupied = hist >= max(int(peak * valley_frac), 1)
            runs: list[tuple[int, int]] = []
            start = None
            for i, flag in enumerate(occupied):
                if flag and start is None:
                    start = i
                elif not flag and start is not None:
                    runs.append((start, i - 1))
                    start = None
            if start is not None:
                runs.append((start, len(occupied) - 1))
            if len(runs) < 2:
                continue
            a, b = runs[0]
            c, _d = runs[1]
            gap = float(edges[c] - edges[b + 1])
            lo, hi = float(edges[a]), float(edges[b + 1])
            lower = (yy >= lo) & (yy < hi)
            frac = float(lower.mean())
            if frac < min_frac or frac > max_frac:
                continue
            thick = float(np.percentile(yy[lower], 95) - np.percentile(yy[lower], 5))
            if thick > max_thick or gap < min_gap:
                continue
            if float(luma[sel][lower].mean()) > max_luma:
                continue
            keep[sel[lower]] = False
            n_boards += 1
            n_dropped += int(lower.sum())
    return keep, {"boards": n_boards, "dropped": n_dropped}


def align_ground_heights(
    y: np.ndarray,
    planar_x: np.ndarray,
    planar_z: np.ndarray,
    *,
    grid_w: int,
    grid_h: int,
    stride: float,
    percentile: float = 15.0,
    smooth: int = 1,
    outlier_guard: bool = True,
    outlier_k: float = 4.0,
    outlier_min_stride_frac: float = 0.25,
    outlier_min_neighbors: int = 3,
    estimator: str = "column_top",
    interpolation: str = "bilinear",
) -> tuple[np.ndarray, np.ndarray]:
    """Shift vertical coords so each board's low percentile sits on one height.

    ``planar_z`` is the PLY z after the −z layout (board ``iy`` sits near
    ``-iy * stride``). Buildings keep their height above the local ground;
    only the ground itself moves. Neighbor boards are box-smoothed, then the
    displacement field is bilinearly interpolated from board centers. Unlike
    a constant shift per board, this field is continuous across every seam;
    ``interpolation="constant"`` keeps the old blockwise behavior. Continuous
    alignment removes displacement jumps, not semantic/color discontinuities.

    ``outlier_guard``（默认开）：逐格地面值若是**邻域离群点**则回退为邻域
    中位数，再做平滑与对齐。本工序的职责是修窗格间的小台阶；当某格
    p15 被异常深的内容（如 topo fill_down 的托底实心柱，可低于地面
    20+ 体素）毒化时，直接对齐会把整格抬升同等幅度、格间撕裂成窗格
    裂缝（demo41→42 A/B 证实）。判据：与 3×3 邻域（不含自身，至少
    ``outlier_min_neighbors`` 个有效格）中位数的差超过
    ``max(outlier_k·1.4826·MAD, outlier_min_stride_frac·stride)``。
    邻域格数不足（如两格小世界）不判定，保持原行为；平滑、渐变的真实
    地形高差不是局部离群点，不受影响。

    ``estimator="column_top"``（默认）：地面 = 每格内**柱顶面**的低分位。
    同一平面柱（宽 ≈ stride/32 = 1 体素）只取最高点（地表），地下的
    实心质量（topo fill_down 托底柱、暗底壳）不参与分位数——点云
    p15 在深柱占比 >15% 的格会被拉到地下（demo41 窗格裂缝根因），
    柱顶估计对其构造免疫；相邻深格连成片时邻域 guard 也会失效，
    必须在估计端解决（demo43 残余裂缝）。``"points"`` 为旧行为。
    """
    if stride <= 0:
        raise ValueError("stride must be > 0")
    if estimator not in ("column_top", "points"):
        raise ValueError(f"unknown ground estimator {estimator!r}")
    y = np.asarray(y, dtype=np.float64)
    out = y.copy()
    ix = np.clip(np.rint(np.asarray(planar_x, dtype=np.float64) / stride), 0, grid_w - 1).astype(np.int64)
    iy = np.clip(np.rint(-np.asarray(planar_z, dtype=np.float64) / stride), 0, grid_h - 1).astype(np.int64)
    if estimator == "column_top":
        col_q = float(stride) / 32.0  # 1 体素柱宽（stride = 32 体素窗格距）
        cx = np.floor(np.asarray(planar_x, dtype=np.float64) / col_q).astype(np.int64)
        cz = np.floor(np.asarray(planar_z, dtype=np.float64) / col_q).astype(np.int64)
        cx0, cz0 = int(cx.min()), int(cz.min())
        ncz = int(cz.max()) - cz0 + 1
        col_key = (cx - cx0) * ncz + (cz - cz0)
    ground = np.full((grid_h, grid_w), np.nan, dtype=np.float64)
    for jy in range(grid_h):
        for jx in range(grid_w):
            sel = (ix == jx) & (iy == jy)
            if int(sel.sum()) < 8:
                continue
            if estimator == "column_top":
                _, inv = np.unique(col_key[sel], return_inverse=True)
                tops = np.full(int(inv.max()) + 1, -np.inf, dtype=np.float64)
                np.maximum.at(tops, inv, y[sel])
                ground[jy, jx] = float(np.percentile(tops, percentile))
            else:
                ground[jy, jx] = float(np.percentile(y[sel], percentile))
    if outlier_guard:
        finite_g = ground[np.isfinite(ground)]
        if finite_g.size >= 4:
            med = float(np.median(finite_g))
            scale = 1.4826 * float(np.median(np.abs(finite_g - med)))
            tol = max(
                float(outlier_k) * scale,
                float(outlier_min_stride_frac) * float(stride),
            )
            for jy in range(grid_h):
                for jx in range(grid_w):
                    g0 = ground[jy, jx]
                    if not np.isfinite(g0):
                        continue
                    y0, y1 = max(0, jy - 1), min(grid_h, jy + 2)
                    x0, x1 = max(0, jx - 1), min(grid_w, jx + 2)
                    patch = ground[y0:y1, x0:x1].copy()
                    patch[jy - y0, jx - x0] = np.nan
                    vals = patch[np.isfinite(patch)]
                    if vals.size < int(outlier_min_neighbors):
                        continue
                    ref = float(np.median(vals))
                    if abs(g0 - ref) > tol:
                        ground[jy, jx] = ref  # 估计失效格回退邻域，不巨幅抬升
    smoothed = ground.copy()
    rad = int(smooth)
    if rad > 0:
        for jy in range(grid_h):
            for jx in range(grid_w):
                y0, y1 = max(0, jy - rad), min(grid_h, jy + rad + 1)
                x0, x1 = max(0, jx - rad), min(grid_w, jx + rad + 1)
                patch = ground[y0:y1, x0:x1]
                if np.isfinite(patch).any():
                    smoothed[jy, jx] = float(np.nanmean(patch))
    finite = smoothed[np.isfinite(smoothed)]
    if finite.size == 0:
        return out, ground
    target = float(np.median(finite))
    if interpolation == "constant":
        shift = np.zeros_like(y)
        for jy in range(grid_h):
            for jx in range(grid_w):
                if not np.isfinite(smoothed[jy, jx]):
                    continue
                sel = (ix == jx) & (iy == jy)
                shift[sel] = smoothed[jy, jx] - target
    elif interpolation == "bilinear":
        field = smoothed.copy()
        missing = ~np.isfinite(field)
        if missing.any():
            from scipy.ndimage import distance_transform_edt

            nearest = distance_transform_edt(
                missing, return_distances=False, return_indices=True
            )
            field[missing] = field[nearest[0][missing], nearest[1][missing]]
        u = np.clip(np.asarray(planar_x, dtype=np.float64) / stride, 0.0, grid_w - 1.0)
        v = np.clip(-np.asarray(planar_z, dtype=np.float64) / stride, 0.0, grid_h - 1.0)
        x0 = np.floor(u).astype(np.int64)
        y0 = np.floor(v).astype(np.int64)
        x1 = np.minimum(x0 + 1, grid_w - 1)
        y1 = np.minimum(y0 + 1, grid_h - 1)
        tx = u - x0
        ty = v - y0
        height = (
            field[y0, x0] * (1.0 - tx) * (1.0 - ty)
            + field[y0, x1] * tx * (1.0 - ty)
            + field[y1, x0] * (1.0 - tx) * ty
            + field[y1, x1] * tx * ty
        )
        shift = height - target
    else:
        raise ValueError(f"unknown ground interpolation {interpolation!r}")
    return out - shift, ground


def _pack_xyz(xyz: torch.Tensor) -> torch.Tensor:
    return xyz[:, 0].long() * 1_000_000 + xyz[:, 1].long() * 1_000 + xyz[:, 2].long()


def _decoder_logits(dec, local_slat):
    """SparseTransformer + LayerNorm + out_layer. Same path as ``forward`` minus ``to_representation``."""
    from trellis.models.structured_latent_vae.base import SparseTransformerBase

    h = SparseTransformerBase.forward(dec, local_slat)
    h = h.type(local_slat.dtype)
    h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
    return dec.out_layer(h)


@torch.no_grad()
def decode_slat_windows_logit_blend(
    pipeline,
    slat,
    coords: torch.Tensor,
    windows: Sequence[WindowSpec],
    out_dir: str,
    *,
    tile_span: float = 1.0,
    overlap_ratio: float = 0.5,
    flip_y: bool = True,
    world_voxel: tuple[int, int, int] | None = None,
    sigma_vox: float = 16.0,
    emit_mode: str = "overlap",
    kernel_sigma_local: float = 0.03,
    min_opacity: float = 0.01,
    opacity_mode: str = "multiply",
    formats: tuple = ("gaussian",),
    axis1_low_fade: float = 0.0,
    ground_align: dict | None = None,
    drop_underside: dict | bool | None = None,
    dual_decode: dict | None = None,
) -> str:
    """Decode overlapping windows; average pre-tanh logits by planar center weight.

    ``axis1_low_fade`` (voxels): if >0 and window has a −y neighbor
    (``grid_index[1] > 0``), multiply fusion weights by a ramp that is 0 at
    local y=0 and 1 at local y>=fade (§0.22 one-sided horizontal seams).
    """
    import trellis.modules.sparse as sp
    from plyfile import PlyData

    from .overlap_blend import _save_ply_vertices, transform_gaussian_vertices

    if "gaussian" not in formats:
        raise ValueError("logit_blend only emits gaussians")
    if sigma_vox <= 0:
        raise ValueError("sigma_vox must be > 0")
    if axis1_low_fade < 0:
        raise ValueError("axis1_low_fade must be >= 0")
    emit_mode = str(emit_mode).lower().strip()
    if emit_mode not in ("tile", "overlap"):
        raise ValueError(f"unknown emit_mode {emit_mode!r}")

    os.makedirs(out_dir, exist_ok=True)
    stride = tile_span * (1.0 - overlap_ratio)
    y_sign = -1.0 if flip_y else 1.0
    device = slat.feats.device
    dec = pipeline.models["slat_decoder_gs"]
    for name, m in list(pipeline.models.items()):
        if m is not dec:
            m.cpu()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if world_voxel is None:
        world_voxel = (
            max(w.end[0] for w in windows),
            max(w.end[1] for w in windows),
            max(w.end[2] for w in windows),
        )

    world_xyz = coords[:, 1:].long().to(device)
    n = int(world_xyz.shape[0])
    world_key = _pack_xyz(world_xyz)
    order = torch.argsort(world_key)
    sorted_key = world_key[order]

    # v8 dual-world: blend selected ATTRIBUTE logits across env + per-class
    # worlds (default: color only; geometry/opacity stay env).
    _ATTR_KEY = {"color": "_features_dc", "opacity": "_opacity", "scaling": "_scaling",
                 "rotation": "_rotation", "xyz": "_xyz"}
    dual_col = None
    if dual_decode is not None:
        ranges = []
        for attr in dual_decode.get("blend_attrs", ["color"]):
            a0, a1 = dec.layout[_ATTR_KEY[attr]]["range"]
            ranges.append((attr, a0, a1))
        dual_col = {
            "ranges": ranges,
            "class_feats": dual_decode["class_feats"].to(device),  # [F,N,C]
            "weights": dual_decode["weights"].to(device).float(),  # [N,F]
            "w_max": float(dual_decode.get("w_max", 1.0)),        # cap blend strength
        }

    acc = None
    wsum = torch.zeros(n, device=device, dtype=torch.float32)
    covered = 0

    for win in windows:
        mask = _coords_in_window(coords[:, 1:].to(device), win)
        idx = mask.nonzero(as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        origin = torch.tensor(win.origin, device=device, dtype=torch.long)
        local_xyz = world_xyz[idx] - origin
        local_coords = torch.cat(
            [torch.zeros((idx.numel(), 1), device=device, dtype=torch.int32), local_xyz.int()],
            dim=1,
        )
        local_slat = sp.SparseTensor(feats=slat.feats[idx], coords=local_coords)
        h = _decoder_logits(dec, local_slat)
        h_xyz = h.coords[:, 1:].long()
        h_world = h_xyz + origin
        h_key = _pack_xyz(h_world)
        pos = torch.searchsorted(sorted_key, h_key)
        if pos.numel() == 0 or int(pos.max()) >= n or not torch.equal(sorted_key[pos], h_key):
            raise RuntimeError(f"logit_blend coord lookup failed in window {win.grid_index}")
        dst = order[pos]
        if dual_col is not None:
            # Blend selected attribute logits across worlds; dst aligns the
            # decoder's possibly-reordered rows back to global coords order.
            wc = dual_col["weights"][dst]              # [nwin,F]
            wc = wc.clamp(max=dual_col["w_max"])       # cap per-class share, keep shoulder
            w_csum = wc.sum(1, keepdim=True).clamp(0.0, 1.0)
            n_cls = dual_col["class_feats"].shape[0]
            cls_decoded = []
            for ci in range(n_cls):
                cf = dual_col["class_feats"][ci]
                cls_slat = sp.SparseTensor(feats=cf[idx], coords=local_coords)
                hc = _decoder_logits(dec, cls_slat)
                if not torch.equal(hc.coords, h.coords):
                    raise RuntimeError("dual_blend class logits coord mismatch")
                cls_decoded.append(hc.feats)
                del hc, cls_slat
            full = h.feats.clone()
            for _attr, a0, a1 in dual_col["ranges"]:
                seg = h.feats[:, a0:a1] * (1.0 - w_csum)
                for ci in range(n_cls):
                    seg = seg + cls_decoded[ci][:, a0:a1] * wc[:, ci:ci + 1]
                full[:, a0:a1] = seg.to(full.dtype)
            h = h.replace(feats=full)
            del cls_decoded
        center = torch.tensor(win.center[:2], device=device, dtype=torch.float32)
        delta = h_world[:, :2].float() - center
        weight = torch.exp(-0.5 * (delta * delta).sum(dim=1) / (sigma_vox * sigma_vox))
        fade_vox = float(axis1_low_fade)
        if fade_vox > 0 and int(win.grid_index[1]) > 0:
            local_y = (h_world[:, 1] - origin[1]).float()
            fade = (local_y / fade_vox).clamp(0.0, 1.0)
            weight = weight * fade
        logits = h.feats.float()
        if acc is None:
            acc = torch.zeros(n, logits.shape[1], device=device, dtype=torch.float32)
        acc.index_add_(0, dst, logits * weight[:, None])
        wsum.index_add_(0, dst, weight)
        covered += 1
        del h, local_slat, logits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if acc is None or covered == 0:
        raise RuntimeError("logit_blend decoded no windows")
    alive = wsum > 0
    acc[alive] = acc[alive] / wsum[alive, None]

    parts = []
    n_kept_vox = 0
    raw_gaussians = 0
    kept_gaussians = 0
    sv_sigma = float(kernel_sigma_local)

    for win in windows:
        tag = f"{win.grid_index[0]},{win.grid_index[1]}"
        win_dir = os.path.join(out_dir, f"win_{tag}")
        os.makedirs(win_dir, exist_ok=True)

        if emit_mode == "tile":
            aabb = exclusive_decode_aabb(win, windows, world_voxel)
            if aabb[0][0] == aabb[0][1] or aabb[1][0] == aabb[1][1]:
                continue
            x0, x1 = aabb[0]
            y0, y1 = aabb[1]
            z0, z1 = aabb[2]
            sel = (
                alive
                & (world_xyz[:, 0] >= x0)
                & (world_xyz[:, 0] < x1)
                & (world_xyz[:, 1] >= y0)
                & (world_xyz[:, 1] < y1)
                & (world_xyz[:, 2] >= z0)
                & (world_xyz[:, 2] < z1)
            )
            decode_origin = torch.tensor((x0, y0, z0), device=device, dtype=torch.long)
        else:
            mask = _coords_in_window(coords[:, 1:].to(device), win)
            sel = alive & mask
            decode_origin = torch.tensor(win.origin, device=device, dtype=torch.long)

        idx = sel.nonzero(as_tuple=False).flatten()
        meta = {
            "window_index": win.index,
            "grid_index": list(win.grid_index),
            "num_voxels": int(idx.numel()),
            "decode": f"logit_blend_{emit_mode}",
        }
        if idx.numel() == 0:
            with open(os.path.join(win_dir, "window_info.json"), "w") as f:
                json.dump(meta, f, indent=2)
            continue

        local_xyz = world_xyz[idx] - decode_origin
        local_coords = torch.cat(
            [torch.zeros((idx.numel(), 1), device=device, dtype=torch.int32), local_xyz.int()],
            dim=1,
        )
        fused = sp.SparseTensor(feats=acc[idx], coords=local_coords)
        g = dec.to_representation(fused)[0]
        ply_path = os.path.join(win_dir, "mesh.ply")
        g.save_ply(ply_path)
        ply = PlyData.read(ply_path)
        v = np.array(ply["vertex"].data.copy())
        ix, iy, _ = win.grid_index
        tx = float(ix) * stride
        tz = -float(iy) * stride
        # Apply the same similarity transform to centers, log-scales, and rotations.
        transform = np.diag([tile_span, tile_span * y_sign, -tile_span])
        v = transform_gaussian_vertices(v, transform, np.array([tx, 0.0, tz]))

        if emit_mode == "overlap":
            w = _soft_voronoi_planar_weights(
                v["x"],
                v["z"],
                win,
                windows,
                stride=stride,
                tile_span=tile_span,
                temperature=max(sv_sigma, 1e-3),
            )
            new_logit, keep = _crossfade_opacity_logits(
                v["opacity"], w, min_opacity=min_opacity, mode=opacity_mode
            )
            v = v.copy()
            v["opacity"] = new_logit.astype(v["opacity"].dtype)
            raw_gaussians += int(v.shape[0])
            v = v[keep]
            kept_gaussians += int(v.shape[0])
            meta["num_gaussians_raw"] = int(keep.shape[0])
            meta["num_gaussians_kept"] = int(keep.sum())
        else:
            raw_gaussians += int(v.shape[0])
            kept_gaussians += int(v.shape[0])

        with open(os.path.join(win_dir, "window_info.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if v.shape[0] == 0:
            del g, fused
            continue
        parts.append(v)
        n_kept_vox += int(idx.numel())
        del g, fused
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not parts:
        raise RuntimeError("logit_blend produced no gaussians")
    merged = np.concatenate(parts, axis=0)
    underside_meta = None
    if drop_underside:
        cfg = drop_underside if isinstance(drop_underside, dict) else {}
        keep, underside_meta = drop_detached_underside(
            merged["y"],
            merged["x"],
            merged["z"],
            gaussian_luma(merged),
            grid_w=int(cfg.get("grid_w", max(w.grid_index[0] for w in windows) + 1)),
            grid_h=int(cfg.get("grid_h", max(w.grid_index[1] for w in windows) + 1)),
            stride=stride,
            min_frac=float(cfg.get("min_frac", 0.02)),
            max_frac=float(cfg.get("max_frac", 0.40)),
            max_thick=float(cfg.get("max_thick", 0.03)),
            min_gap=float(cfg.get("min_gap", 0.012)),
            max_luma=float(cfg.get("max_luma", 0.20)),
        )
        if not bool(keep.all()):
            merged = merged[keep]
            print(
                f"[drop_underside] boards={underside_meta['boards']} "
                f"dropped={underside_meta['dropped']} kept={int(keep.sum())}"
            )
    ground_meta = None
    if ground_align:
        gy, ground = align_ground_heights(
            merged["y"],
            merged["x"],
            merged["z"],
            grid_w=int(ground_align.get("grid_w", max(w.grid_index[0] for w in windows) + 1)),
            grid_h=int(ground_align.get("grid_h", max(w.grid_index[1] for w in windows) + 1)),
            stride=stride,
            percentile=float(ground_align.get("percentile", 15.0)),
            smooth=int(ground_align.get("smooth", 1)),
            interpolation=str(ground_align.get("interpolation", "bilinear")),
        )
        merged = merged.copy()
        merged["y"] = gy.astype(merged["y"].dtype)
        ground_meta = {
            "percentile": float(ground_align.get("percentile", 15.0)),
            "smooth": int(ground_align.get("smooth", 1)),
            "interpolation": str(ground_align.get("interpolation", "bilinear")),
            "cell_ground": [
                [None if not np.isfinite(v) else round(float(v), 5) for v in row]
                for row in ground
            ],
        }
        finite_g = ground[np.isfinite(ground)]
        span = float(finite_g.max() - finite_g.min()) if finite_g.size else 0.0
        print(
            f"[ground_align] cells={int(finite_g.size)} "
            f"p{ground_align.get('percentile', 15)} span={span:.4f}"
        )
    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _save_ply_vertices(scene_ply, merged)
    with open(os.path.splitext(scene_ply)[0] + "_meta.json", "w") as f:
        json.dump(
            {
                "mode": f"latent_multidiffusion_logit_blend_{emit_mode}_decode",
                "num_windows": len(windows),
                "num_windows_decoded": covered,
                "num_gaussians": int(merged.shape[0]),
                "num_gaussians_raw": raw_gaussians,
                "num_gaussians_kept": kept_gaussians,
                "num_voxels": n_kept_vox,
                "stride": stride,
                "tile_span": tile_span,
                "flip_y": flip_y,
                "world_voxel": list(world_voxel),
                "logit_blend_sigma_vox": sigma_vox,
                "emit_mode": emit_mode,
                "kernel_sigma_local": kernel_sigma_local if emit_mode == "overlap" else None,
                "opacity_mode": opacity_mode if emit_mode == "overlap" else None,
                "axis1_low_fade": float(axis1_low_fade),
                "drop_underside": underside_meta,
                "ground_align": ground_meta,
            },
            f,
            indent=2,
        )
    return scene_ply
