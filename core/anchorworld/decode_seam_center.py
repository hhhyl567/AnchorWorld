"""Seam-centered decode: boundary voxels see APE/Swin as object-interior.

Interior voxels keep the nearest-window decode (local coords near the cube
center).  Voxels near a Voronoi seam are *re*-decoded inside a 64³ crop whose
origin is shifted so the seam sits at local ≈32.  That is the training-free
fix for 「接缝落在物体左右墙」— the decoder never sees local 0/63 on the
seam itself.

``decode_mode=seam_center``, optional ``seam_center_band`` (voxels, default 8).
"""

from __future__ import annotations

import gc
import json
import os
from typing import Sequence

import numpy as np
import torch

from core.anchorworld.center_blend import center_keep_weights
from core.anchorworld.decode_center_blend import (
    _PLY_FIELDS,
    _coords_in_window_np,
    _pack,
    _placed_channels,
)
from core.anchorworld.window_grid import WindowSpec


def _window_contains(xyz: np.ndarray, origin: np.ndarray, size: int) -> np.ndarray:
    return (
        (xyz[:, 0] >= origin[0])
        & (xyz[:, 0] < origin[0] + size)
        & (xyz[:, 1] >= origin[1])
        & (xyz[:, 1] < origin[1] + size)
        & (xyz[:, 2] >= origin[2])
        & (xyz[:, 2] < origin[2] + size)
    )


def _seam_pairs(windows: Sequence[WindowSpec]) -> list[tuple[WindowSpec, WindowSpec, str]]:
    """Adjacent planar window pairs that share a Voronoi edge (4-connected)."""
    by_grid = {tuple(w.grid_index[:2]): w for w in windows}
    pairs: list[tuple[WindowSpec, WindowSpec, str]] = []
    for (ix, iy), w in by_grid.items():
        right = by_grid.get((ix + 1, iy))
        if right is not None:
            pairs.append((w, right, "x"))
        up = by_grid.get((ix, iy + 1))
        if up is not None:
            pairs.append((w, up, "y"))
    return pairs


@torch.no_grad()
def decode_slat_windows_seam_center(
    pipeline,
    slat,
    coords: torch.Tensor,
    windows: Sequence[WindowSpec],
    out_dir: str,
    *,
    tile_span: float = 1.0,
    overlap_ratio: float = 0.5,
    flip_y: bool = True,
    formats: tuple = ("gaussian",),
    band: float = 8.0,
) -> str:
    """Nearest-center interior + seam-centered redecode for the boundary band."""
    import trellis.modules.sparse as sp

    from .overlap_blend import _save_ply_vertices

    if not windows:
        raise ValueError("windows must be non-empty")
    if band <= 0:
        raise ValueError("band must be > 0")
    os.makedirs(out_dir, exist_ok=True)
    stride_w = tile_span * (1.0 - overlap_ratio)
    y_sign = -1.0 if flip_y else 1.0
    size = int(windows[0].size)
    half = size // 2
    resolution = int(getattr(pipeline.models["slat_decoder_gs"], "resolution", 64))
    num_gs = int(pipeline.models["slat_decoder_gs"].rep_config["num_gaussians"])
    device = coords.device

    xyz_np = coords[:, 1:].detach().cpu().numpy().astype(np.int64)
    n = xyz_np.shape[0]
    # Softmax over centers with a tiny band → essentially hard nearest ownership,
    # but still yields a second-best distance for the seam mask.
    weights = center_keep_weights(xyz_np, windows, band=max(band, 1.0), temp=0.5)
    owner = np.argmax(weights, axis=1)
    # Distance gap to second-nearest covering center (voxels).
    centers = np.array([w.center for w in windows], dtype=np.float64)
    origins = np.array([w.origin for w in windows], dtype=np.float64)
    ends = np.array([w.end for w in windows], dtype=np.float64)
    inside = np.ones((n, len(windows)), dtype=bool)
    for axis in range(3):
        inside &= xyz_np[:, axis : axis + 1] >= origins[None, :, axis]
        inside &= xyz_np[:, axis : axis + 1] < ends[None, :, axis]
    dx = xyz_np[:, None, 0] - centers[None, :, 0]
    dy = xyz_np[:, None, 1] - centers[None, :, 1]
    dist = np.sqrt(dx * dx + dy * dy)
    dist = np.where(inside, dist, np.inf)
    order = np.argsort(dist, axis=1)
    d0 = dist[np.arange(n), order[:, 0]]
    d1 = dist[np.arange(n), order[:, 1]] if len(windows) > 1 else np.full(n, np.inf)
    # Geometric half-width ≈ band/2 along a straight seam when using delta≤band
    # in center_keep_weights; here use absolute gap so ~band voxels around seam.
    is_seam = np.isfinite(d1) & ((d1 - d0) <= band)

    sx = int(xyz_np[:, 0].max()) + 1
    sy = int(xyz_np[:, 1].max()) + 1
    sz = int(xyz_np[:, 2].max()) + 1
    world_lim = np.array([sx, sy, sz], dtype=np.int64)

    acc_xyz = np.zeros((n, num_gs, 3), dtype=np.float64)
    acc_dc = np.zeros((n, num_gs, 3), dtype=np.float64)
    acc_prob = np.zeros((n, num_gs), dtype=np.float64)
    acc_scale = np.zeros((n, num_gs, 3), dtype=np.float64)
    acc_rot = np.zeros((n, num_gs, 4), dtype=np.float64)
    filled = np.zeros(n, dtype=bool)

    def _decode_crop(sel: np.ndarray, origin: np.ndarray, place_origin: np.ndarray) -> None:
        nonlocal filled
        if sel.size == 0:
            return
        local_xyz = torch.as_tensor(xyz_np[sel], device=device) - torch.as_tensor(
            origin, device=device, dtype=torch.int64
        )
        local_coords = torch.cat(
            [
                torch.zeros((sel.size, 1), device=device, dtype=torch.int32),
                local_xyz.int(),
            ],
            dim=1,
        )
        feat_idx = torch.as_tensor(sel, device=slat.feats.device, dtype=torch.long)
        local_slat = sp.SparseTensor(feats=slat.feats[feat_idx], coords=local_coords)
        outputs = pipeline.decode_slat(local_slat, list(formats))
        if "gaussian" not in outputs:
            del local_slat, outputs
            return
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        if g.get_xyz.shape[0] != sel.size * num_gs:
            raise RuntimeError(
                f"gaussian count {g.get_xyz.shape[0]} != {sel.size}*{num_gs}"
            )
        # Place by the decoder cube's voxel origin (same convention as halo/global).
        tx = float(place_origin[0]) * tile_span / float(size)
        tz = -float(place_origin[1]) * tile_span / float(size)
        model, xyz, f_dc, prob, log_scale, rotation = _placed_channels(
            g, tx=tx, tz=tz, tile_span=tile_span, y_sign=y_sign
        )
        means = model.reshape(sel.size, num_gs, 3).mean(axis=1)
        expected = (local_xyz.detach().float().cpu().numpy() + 0.5) / float(resolution) - 0.5
        if float(np.abs(means - expected).max()) > 0.05:
            raise RuntimeError(
                "gaussian/voxel order mismatch; "
                f"max |mean-center|={float(np.abs(means - expected).max()):.4f}"
            )
        acc_xyz[sel] = xyz.reshape(sel.size, num_gs, 3)
        acc_dc[sel] = f_dc.reshape(sel.size, num_gs, 3)
        acc_prob[sel] = np.clip(prob.reshape(sel.size, num_gs), 1e-4, 1.0 - 1e-4)
        acc_scale[sel] = log_scale.reshape(sel.size, num_gs, 3)
        acc_rot[sel] = rotation.reshape(sel.size, num_gs, 4)
        filled[sel] = True
        del g, outputs, local_slat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 1: interior voxels from owner windows (full window context).
    interior = np.nonzero(~is_seam)[0]
    for wi, win in enumerate(windows):
        mask = (owner == wi) & (~is_seam)
        sel_own = np.nonzero(mask)[0]
        if sel_own.size == 0:
            continue
        # Decode all voxels in the window for context; write only interior owners.
        in_win = np.nonzero(_coords_in_window_np(xyz_np, win))[0]
        if in_win.size == 0:
            continue
        # Temporary buffer via decoding the whole window then copying owners.
        local_xyz = torch.as_tensor(xyz_np[in_win], device=device) - torch.tensor(
            win.origin, device=device, dtype=torch.int64
        )
        local_coords = torch.cat(
            [
                torch.zeros((in_win.size, 1), device=device, dtype=torch.int32),
                local_xyz.int(),
            ],
            dim=1,
        )
        feat_idx = torch.as_tensor(in_win, device=slat.feats.device, dtype=torch.long)
        local_slat = sp.SparseTensor(feats=slat.feats[feat_idx], coords=local_coords)
        outputs = pipeline.decode_slat(local_slat, list(formats))
        if "gaussian" not in outputs:
            continue
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        tx = float(win.grid_index[0]) * stride_w
        tz = -float(win.grid_index[1]) * stride_w
        model, xyz, f_dc, prob, log_scale, rotation = _placed_channels(
            g, tx=tx, tz=tz, tile_span=tile_span, y_sign=y_sign
        )
        # Map in_win rows → which are interior owners
        own_set = set(sel_own.tolist())
        keep_rows = [i for i, vid in enumerate(in_win.tolist()) if vid in own_set]
        if not keep_rows:
            del g, outputs, local_slat
            continue
        keep_rows = np.asarray(keep_rows, dtype=np.int64)
        vids = in_win[keep_rows]
        acc_xyz[vids] = xyz.reshape(in_win.size, num_gs, 3)[keep_rows]
        acc_dc[vids] = f_dc.reshape(in_win.size, num_gs, 3)[keep_rows]
        acc_prob[vids] = np.clip(prob.reshape(in_win.size, num_gs), 1e-4, 1.0 - 1e-4)[keep_rows]
        acc_scale[vids] = log_scale.reshape(in_win.size, num_gs, 3)[keep_rows]
        acc_rot[vids] = rotation.reshape(in_win.size, num_gs, 4)[keep_rows]
        filled[vids] = True
        del g, outputs, local_slat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 2: seam voxels in seam-centered 64³ crops (tiled along the seam).
    pairs = _seam_pairs(windows)
    seam_idx = np.nonzero(is_seam)[0]
    n_seam_decoded = 0
    for wa, wb, axis in pairs:
        c0 = np.asarray(wa.center, dtype=np.float64)
        c1 = np.asarray(wb.center, dtype=np.float64)
        seam_pt = 0.5 * (c0 + c1)
        # Voxels near this particular seam (closer to this pair than others).
        # Approximate: planar distance to the seam line segment midpoint + axis.
        if axis == "x":
            seam_coord = seam_pt[0]
            near = seam_idx[
                np.abs(xyz_np[seam_idx, 0].astype(np.float64) - seam_coord) <= band
            ]
        else:
            seam_coord = seam_pt[1]
            near = seam_idx[
                np.abs(xyz_np[seam_idx, 1].astype(np.float64) - seam_coord) <= band
            ]
        if near.size == 0:
            continue
        # Tile along the orthogonal planar axis in steps of ``half``.
        other = 1 if axis == "x" else 0
        vals = xyz_np[near, other]
        t0 = int(vals.min())
        t1 = int(vals.max()) + 1
        for t_start in range(max(0, t0 - half), t1, half):
            origin = np.zeros(3, dtype=np.int64)
            if axis == "x":
                origin[0] = int(np.clip(round(seam_coord) - half, 0, max(0, world_lim[0] - size)))
                origin[1] = int(np.clip(t_start, 0, max(0, world_lim[1] - size)))
            else:
                origin[1] = int(np.clip(round(seam_coord) - half, 0, max(0, world_lim[1] - size)))
                origin[0] = int(np.clip(t_start, 0, max(0, world_lim[0] - size)))
            origin[2] = 0
            # Context = all voxels in crop; write only still-unfilled seam voxels in crop.
            in_crop = np.nonzero(_window_contains(xyz_np, origin, size))[0]
            if in_crop.size == 0:
                continue
            write = in_crop[is_seam[in_crop] & (~filled[in_crop])]
            if write.size == 0:
                # Still need context decode if some seam voxels need filling — decode full crop
                # only when there is something to write.
                continue
            # Decode full crop for context, then copy write rows.
            local_xyz = torch.as_tensor(xyz_np[in_crop], device=device) - torch.as_tensor(
                origin, device=device, dtype=torch.int64
            )
            local_coords = torch.cat(
                [
                    torch.zeros((in_crop.size, 1), device=device, dtype=torch.int32),
                    local_xyz.int(),
                ],
                dim=1,
            )
            feat_idx = torch.as_tensor(in_crop, device=slat.feats.device, dtype=torch.long)
            local_slat = sp.SparseTensor(feats=slat.feats[feat_idx], coords=local_coords)
            outputs = pipeline.decode_slat(local_slat, list(formats))
            if "gaussian" not in outputs:
                continue
            g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
            tx = float(origin[0]) * tile_span / float(size)
            tz = -float(origin[1]) * tile_span / float(size)
            model, xyz, f_dc, prob, log_scale, rotation = _placed_channels(
                g, tx=tx, tz=tz, tile_span=tile_span, y_sign=y_sign
            )
            write_set = set(write.tolist())
            keep_rows = [i for i, vid in enumerate(in_crop.tolist()) if vid in write_set]
            keep_rows = np.asarray(keep_rows, dtype=np.int64)
            vids = in_crop[keep_rows]
            acc_xyz[vids] = xyz.reshape(in_crop.size, num_gs, 3)[keep_rows]
            acc_dc[vids] = f_dc.reshape(in_crop.size, num_gs, 3)[keep_rows]
            acc_prob[vids] = np.clip(prob.reshape(in_crop.size, num_gs), 1e-4, 1.0 - 1e-4)[
                keep_rows
            ]
            acc_scale[vids] = log_scale.reshape(in_crop.size, num_gs, 3)[keep_rows]
            acc_rot[vids] = rotation.reshape(in_crop.size, num_gs, 4)[keep_rows]
            filled[vids] = True
            n_seam_decoded += int(vids.size)
            del g, outputs, local_slat
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Fallback: any remaining seam voxels → owner window (should be rare at borders).
    missing = np.nonzero(~filled)[0]
    if missing.size:
        for wi, win in enumerate(windows):
            sel = missing[(owner[missing] == wi)]
            if sel.size == 0:
                continue
            _decode_crop(sel, np.asarray(win.origin, dtype=np.int64), np.asarray(win.origin, dtype=np.int64))

    if not filled.all():
        raise RuntimeError(f"seam_center left {int((~filled).sum())} voxels undecoded")

    logit = np.log(acc_prob / (1.0 - acc_prob))
    n_out = n * num_gs
    dtype = np.dtype([(name, "<f4") for name in _PLY_FIELDS])
    out = np.empty(n_out, dtype=dtype)
    flat_xyz = acc_xyz.reshape(n_out, 3)
    flat_dc = acc_dc.reshape(n_out, 3)
    flat_scale = acc_scale.reshape(n_out, 3)
    flat_rot = acc_rot.reshape(n_out, 4)
    out["x"], out["y"], out["z"] = flat_xyz[:, 0], flat_xyz[:, 1], flat_xyz[:, 2]
    out["nx"], out["ny"], out["nz"] = 0.0, 0.0, 0.0
    out["f_dc_0"], out["f_dc_1"], out["f_dc_2"] = flat_dc[:, 0], flat_dc[:, 1], flat_dc[:, 2]
    out["opacity"] = logit.reshape(n_out).astype(np.float32)
    out["scale_0"], out["scale_1"], out["scale_2"] = (
        flat_scale[:, 0],
        flat_scale[:, 1],
        flat_scale[:, 2],
    )
    out["rot_0"], out["rot_1"], out["rot_2"], out["rot_3"] = (
        flat_rot[:, 0],
        flat_rot[:, 1],
        flat_rot[:, 2],
        flat_rot[:, 3],
    )

    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _save_ply_vertices(scene_ply, out)
    with open(os.path.splitext(scene_ply)[0] + "_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": "latent_multidiffusion_seam_center_decode",
                "num_windows": len(windows),
                "num_voxels": n,
                "num_gaussians": int(n_out),
                "num_seam_voxels": int(is_seam.sum()),
                "num_seam_redecoded": int(n_seam_decoded),
                "seam_center_band": float(band),
                "overlap_ratio": overlap_ratio,
                "stride": stride_w,
                "tile_span": tile_span,
                "flip_y": flip_y,
            },
            f,
            indent=2,
        )
    return scene_ply
