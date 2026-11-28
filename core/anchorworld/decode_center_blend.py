"""Decode overlapping 64³ windows and emit one Gaussian per voxel.

Interior voxels keep the window whose center is nearest (APE sees an object
interior). A narrow band around the Voronoi boundary blends the 32
corresponding Gaussians' placed attributes. No stacked translucent copies.
"""

from __future__ import annotations

import gc
import json
import os
from typing import Sequence

import numpy as np
import torch

from core.anchorworld.center_blend import center_keep_weights
from core.anchorworld.window_grid import WindowSpec

_PLY_FIELDS = (
    "x",
    "y",
    "z",
    "nx",
    "ny",
    "nz",
    "f_dc_0",
    "f_dc_1",
    "f_dc_2",
    "opacity",
    "scale_0",
    "scale_1",
    "scale_2",
    "rot_0",
    "rot_1",
    "rot_2",
    "rot_3",
)


def _pack(xyz: np.ndarray, sx: int, sy: int) -> np.ndarray:
    x = xyz[:, 0].astype(np.int64)
    y = xyz[:, 1].astype(np.int64)
    z = xyz[:, 2].astype(np.int64)
    return x + sx * (y + sy * z)


def _placed_channels(g, *, tx: float, tz: float, tile_span: float, y_sign: float):
    """Model-space Gaussian → placed PLY channels (same frame as tile/overlap)."""
    import utils3d

    model = g.get_xyz.detach().float().cpu().numpy()
    f_dc = (
        g._features_dc.detach()
        .transpose(1, 2)
        .flatten(start_dim=1)
        .contiguous()
        .float()
        .cpu()
        .numpy()
    )
    prob = g.get_opacity.detach().float().cpu().numpy().reshape(-1)
    log_scale = torch.log(g.get_scaling.detach().float()).cpu().numpy()
    rotation = (g._rotation + g.rots_bias[None, :]).detach().float().cpu().numpy()

    transform = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
    xyz = model.astype(np.float64) @ transform.T
    rotation = utils3d.numpy.quaternion_to_matrix(rotation.astype(np.float64))
    rotation = np.matmul(transform, rotation)
    rotation = utils3d.numpy.matrix_to_quaternion(rotation)

    xyz[:, 0] = xyz[:, 0] * tile_span + tx
    xyz[:, 1] = xyz[:, 1] * tile_span * y_sign
    # Planar y → PLY z must negate (docs: voxel (x,y,z)→PLY (x,−z,y)).
    # Same bug as pre-fix save_ply paths (§0.22); without this, overlap
    # copies from adjacent iy windows disagree by ~1 tile.
    xyz[:, 2] = -(xyz[:, 2] * tile_span) + tz
    return model, xyz, f_dc.astype(np.float64), prob.astype(np.float64), log_scale.astype(np.float64), rotation.astype(np.float64)


@torch.no_grad()
def decode_slat_windows_center_blend(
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
    band: float = 16.0,
    temp: float | None = None,
    blend_geometry: bool = False,
) -> str:
    """Overlapping local decode, center ownership, narrow-band attribute blend."""
    import trellis.modules.sparse as sp

    from .overlap_blend import _save_ply_vertices

    if not windows:
        raise ValueError("windows must be non-empty")
    os.makedirs(out_dir, exist_ok=True)
    stride = tile_span * (1.0 - overlap_ratio)
    y_sign = -1.0 if flip_y else 1.0
    resolution = int(getattr(pipeline.models["slat_decoder_gs"], "resolution", 64))
    num_gs = int(pipeline.models["slat_decoder_gs"].rep_config["num_gaussians"])

    xyz_np = coords[:, 1:].detach().cpu().numpy().astype(np.int64)
    n = xyz_np.shape[0]
    weights = center_keep_weights(xyz_np, windows, band=band, temp=temp)
    second = np.partition(weights, -2, axis=1)[:, -2] if weights.shape[1] > 1 else np.zeros(n)
    blended = int((second > 0.02).sum())

    sx = int(xyz_np[:, 0].max()) + 1
    sy = int(xyz_np[:, 1].max()) + 1
    sz = int(xyz_np[:, 2].max()) + 1
    lut = np.full(sx * sy * sz, -1, dtype=np.int64)
    lut[_pack(xyz_np, sx, sy)] = np.arange(n, dtype=np.int64)

    acc_xyz = np.zeros((n, num_gs, 3), dtype=np.float64)
    acc_dc = np.zeros((n, num_gs, 3), dtype=np.float64)
    acc_prob = np.zeros((n, num_gs), dtype=np.float64)
    acc_scale = np.zeros((n, num_gs, 3), dtype=np.float64)
    acc_rot = np.zeros((n, num_gs, 4), dtype=np.float64)
    wsum = np.zeros(n, dtype=np.float64)
    best_w = np.full(n, -1.0, dtype=np.float64)

    for wi, win in enumerate(windows):
        w_col = weights[:, wi]
        if float(w_col.max()) <= 1e-6:
            continue
        mask = _coords_in_window_np(xyz_np, win)
        sel_all = np.nonzero(mask)[0]
        if sel_all.size == 0:
            continue
        # Decode the full window so Swin/APE see the interior context, but only
        # accumulate voxels this window actually owns (center or seam band).
        own = w_col[sel_all] > 1e-4
        if not np.any(own):
            continue

        device = coords.device
        local_xyz = torch.as_tensor(xyz_np[sel_all], device=device) - torch.tensor(
            win.origin, device=device, dtype=torch.int64
        )
        local_coords = torch.cat(
            [
                torch.zeros((sel_all.size, 1), device=device, dtype=torch.int32),
                local_xyz.int(),
            ],
            dim=1,
        )
        feat_idx = torch.as_tensor(sel_all, device=slat.feats.device, dtype=torch.long)
        local_slat = sp.SparseTensor(feats=slat.feats[feat_idx], coords=local_coords)
        outputs = pipeline.decode_slat(local_slat, list(formats))
        if "gaussian" not in outputs:
            del local_slat, outputs
            continue
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        if g.get_xyz.shape[0] != sel_all.size * num_gs:
            raise RuntimeError(
                f"gaussian count {g.get_xyz.shape[0]} != {sel_all.size}*{num_gs}"
            )

        model, xyz, f_dc, prob, log_scale, rotation = _placed_channels(
            g, tx=float(win.grid_index[0]) * stride, tz=-float(win.grid_index[1]) * stride,
            tile_span=tile_span, y_sign=y_sign,
        )
        means = model.reshape(sel_all.size, num_gs, 3).mean(axis=1)
        expected = (local_xyz.detach().float().cpu().numpy() + 0.5) / float(resolution) - 0.5
        if float(np.abs(means - expected).max()) > 0.05:
            raise RuntimeError(
                "gaussian/voxel order mismatch (decoder reordered sparse rows); "
                f"max |mean-center|={float(np.abs(means - expected).max()):.4f}"
            )

        sel = sel_all[own]
        ww = w_col[sel].astype(np.float64)
        groups = np.nonzero(own)[0]
        xyz_g = xyz.reshape(sel_all.size, num_gs, 3)[groups]
        dc_g = f_dc.reshape(sel_all.size, num_gs, 3)[groups]
        prob_g = np.clip(prob.reshape(sel_all.size, num_gs), 1e-4, 1.0 - 1e-4)[groups]
        scale_g = log_scale.reshape(sel_all.size, num_gs, 3)[groups]
        rot_g = rotation.reshape(sel_all.size, num_gs, 4)[groups]

        # Hemisphere alignment against the running quaternion sum.
        ref = acc_rot[sel]
        has = wsum[sel] > 0
        dots = (rot_g * ref).sum(axis=-1)
        flip = (dots < 0) & has[:, None]
        rot_aligned = np.where(flip[..., None], -rot_g, rot_g)

        acc_dc[sel] += ww[:, None, None] * dc_g
        acc_prob[sel] += ww[:, None] * prob_g
        if blend_geometry:
            acc_xyz[sel] += ww[:, None, None] * xyz_g
            acc_scale[sel] += ww[:, None, None] * scale_g
            acc_rot[sel] += ww[:, None, None] * rot_aligned
        else:
            better = ww > best_w[sel]
            if np.any(better):
                acc_xyz[sel[better]] = xyz_g[better]
                acc_scale[sel[better]] = scale_g[better]
                acc_rot[sel[better]] = rot_g[better]
                best_w[sel[better]] = ww[better]
        wsum[sel] += ww

        del g, outputs, local_slat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    valid = wsum > 1e-4
    if not np.any(valid):
        raise RuntimeError("no gaussians decoded from world SLAT")
    inv = (1.0 / wsum[valid])[:, None, None]
    if blend_geometry:
        xyz_o = (acc_xyz[valid] * inv).reshape(-1, 3)
        scale_o = (acc_scale[valid] * inv).reshape(-1, 3)
        rot = acc_rot[valid] * inv
        rot = rot / np.maximum(np.linalg.norm(rot, axis=-1, keepdims=True), 1e-8)
        rot = rot.reshape(-1, 4)
    else:
        xyz_o = acc_xyz[valid].reshape(-1, 3)
        scale_o = acc_scale[valid].reshape(-1, 3)
        rot = acc_rot[valid]
        rot = rot / np.maximum(np.linalg.norm(rot, axis=-1, keepdims=True), 1e-8)
        rot = rot.reshape(-1, 4)
    dc_o = (acc_dc[valid] * inv).reshape(-1, 3)
    prob_o = np.clip((acc_prob[valid] * inv[:, :, 0]).reshape(-1), 1e-4, 1.0 - 1e-4)
    logit = np.log(prob_o / (1.0 - prob_o))

    n_out = xyz_o.shape[0]
    dtype = np.dtype([(name, "<f4") for name in _PLY_FIELDS])
    packed = np.empty(n_out, dtype=dtype)
    packed["x"] = xyz_o[:, 0]
    packed["y"] = xyz_o[:, 1]
    packed["z"] = xyz_o[:, 2]
    packed["nx"] = 0
    packed["ny"] = 0
    packed["nz"] = 0
    packed["f_dc_0"] = dc_o[:, 0]
    packed["f_dc_1"] = dc_o[:, 1]
    packed["f_dc_2"] = dc_o[:, 2]
    packed["opacity"] = logit
    packed["scale_0"] = scale_o[:, 0]
    packed["scale_1"] = scale_o[:, 1]
    packed["scale_2"] = scale_o[:, 2]
    packed["rot_0"] = rot[:, 0]
    packed["rot_1"] = rot[:, 1]
    packed["rot_2"] = rot[:, 2]
    packed["rot_3"] = rot[:, 3]

    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _save_ply_vertices(scene_ply, packed)
    with open(os.path.splitext(scene_ply)[0] + "_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": "latent_multidiffusion_center_blend_decode",
                "num_windows": len(windows),
                "num_voxels": int(n),
                "num_voxels_blended": blended,
                "num_gaussians": int(n_out),
                "stride": stride,
                "tile_span": tile_span,
                "flip_y": flip_y,
                "band": float(band),
                "temp": float(band / 3.0 if temp is None else temp),
                "blend_geometry": bool(blend_geometry),
                "num_gaussians_per_voxel": num_gs,
            },
            f,
            indent=2,
        )
    return scene_ply


def _coords_in_window_np(xyz: np.ndarray, win: WindowSpec) -> np.ndarray:
    o, e = win.origin, win.end
    return (
        (xyz[:, 0] >= o[0])
        & (xyz[:, 0] < e[0])
        & (xyz[:, 1] >= o[1])
        & (xyz[:, 1] < e[1])
        & (xyz[:, 2] >= o[2])
        & (xyz[:, 2] < e[2])
    )
