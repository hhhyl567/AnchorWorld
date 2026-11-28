"""Local spatial–velocity OT fusion of per-anchor flow velocities.

Neighborhood empirical measures in (relative position, velocity). A 1-point
neighborhood is the ordinary weighted mean. Center readout uses the support
nearest the query origin, not the global mean of the barycenter.
"""
from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def neighborhood_offsets(radius: int) -> np.ndarray:
    if radius < 0:
        raise ValueError("radius must be >= 0")
    rng = range(-radius, radius + 1)
    return np.array(list(product(rng, rng, rng)), dtype=np.int64)


def _as_vel_stack(velocities: Sequence[torch.Tensor]) -> torch.Tensor:
    parts = []
    for v in velocities:
        t = v
        if t.ndim == 5:
            if t.shape[0] != 1:
                raise ValueError("expected batch-1 velocity")
            t = t[0]
        if t.ndim != 4:
            raise ValueError(f"velocity must be [C,X,Y,Z], got {tuple(v.shape)}")
        parts.append(t)
    return torch.stack(parts, dim=0)  # [K,C,X,Y,Z]


def _gather_neighborhood(vel: torch.Tensor, offsets: np.ndarray) -> torch.Tensor:
    """vel [K,C,X,Y,Z] → [K,C,T,X,Y,Z] with replicate pad."""
    k, c, x, y, z = vel.shape
    t = offsets.shape[0]
    rad = int(np.abs(offsets).max()) if t else 0
    if rad == 0:
        return vel.unsqueeze(2)
    pad = (rad, rad, rad, rad, rad, rad)
    padded = torch.nn.functional.pad(vel, pad, mode="replicate")
    chunks = []
    for dx, dy, dz in offsets:
        chunks.append(
            padded[
                :,
                :,
                rad + int(dx) : rad + int(dx) + x,
                rad + int(dy) : rad + int(dy) + y,
                rad + int(dz) : rad + int(dz) + z,
            ]
        )
    return torch.stack(chunks, dim=2)


def rms(vel: torch.Tensor | np.ndarray) -> float:
    if isinstance(vel, torch.Tensor):
        sq = vel.detach().float().square().mean().item()
    else:
        sq = float(np.mean(np.square(np.asarray(vel, dtype=np.float64))))
    return float(max(sq, 1e-12) ** 0.5)


def _robust_rms(vel: torch.Tensor) -> float:
    """Deprecated alias: ordinary RMS, not a robust estimator."""
    return rms(vel)


def _sq_cost(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (
        np.sum(a * a, axis=1, keepdims=True)
        + np.sum(b * b, axis=1, keepdims=True).T
        - 2.0 * (a @ b.T)
    )


def hungarian_barycenter_with_stats(
    supports: np.ndarray,
    weights: np.ndarray,
    max_iter: int = 8,
    init: str | int = "mean",
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """supports [K,T,D], weights [K] → (z, last_perms, z_init).

    ``last_perms[k][j]`` is the support index of measure k assigned to slot j
    in the last barycenter update. ``init`` is ``mean``, ``max_anchor``, or an
    integer anchor index.
    """
    k, t, d = supports.shape
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    if init == "mean":
        z = np.tensordot(w, supports, axes=(0, 0)).astype(np.float64, copy=False)
    elif init == "max_anchor":
        z = np.array(supports[int(np.argmax(w))], dtype=np.float64, copy=True)
    elif isinstance(init, (int, np.integer)):
        z = np.array(supports[int(init)], dtype=np.float64, copy=True)
    else:
        raise ValueError(f"unknown init {init!r}")
    z_init = z.copy()
    last_perms = [np.arange(t, dtype=np.int64) for _ in range(k)]
    for _ in range(max_iter):
        z_new = np.zeros_like(z)
        perms: list[np.ndarray] = []
        for ki in range(k):
            if w[ki] < 1e-12:
                perms.append(np.arange(t, dtype=np.int64))
                continue
            cost = np.maximum(_sq_cost(z, supports[ki]), 0.0)
            r, c = linear_sum_assignment(cost)
            perm = np.empty(t, dtype=np.int64)
            perm[r] = c
            perms.append(perm)
            z_new += w[ki] * supports[ki, perm]
        z = z_new
        last_perms = perms
    return z, last_perms, z_init


def center_support_index(z: np.ndarray, spatial_dim: int = 3) -> int:
    dist = np.linalg.norm(z[:, :spatial_dim], axis=1)
    m = dist.min()
    cands = np.flatnonzero(np.isclose(dist, m, atol=1e-12, rtol=0.0))
    return int(cands.min())


def first_moment_velocity(z: np.ndarray, spatial_dim: int = 3) -> np.ndarray:
    return z[:, spatial_dim:].mean(axis=0)


def local_velocity_ot_fuse(
    velocities: Sequence[torch.Tensor],
    weights: torch.Tensor,
    *,
    radius: int = 1,
    sigma_x: float = 1.0,
    sigma_v: float | None = None,
    max_iter: int = 8,
    max_voxels: int | None = None,
    init: str | int = "mean",
    solve_indices: np.ndarray | None = None,
    spatial_dim: int = 3,
) -> tuple[torch.Tensor, dict]:
    """Return fused velocity [C,X,Y,Z] and OT diagnostics.

    ``radius=0`` is ordinary spatial blend. Mixed voxels only are solved with
    Hungarian; nearly one-hot voxels reuse the blend. Center velocity is the
    velocity of the barycenter support nearest the origin (min index on ties).
    """
    vel = _as_vel_stack(velocities)
    w = weights
    if w.ndim == 4 and vel.shape[0] == w.shape[-1]:
        pass
    else:
        raise ValueError(f"weights {tuple(w.shape)} vs K={vel.shape[0]}")
    k, c, x, y, z = vel.shape
    device, dtype = vel.device, vel.dtype
    blend = torch.einsum("kcdhw,dhwk->cdhw", vel, w.to(device=device, dtype=dtype))
    sv = float(sigma_v) if sigma_v is not None else rms(vel)
    sx = float(sigma_x) if sigma_x > 0 else 1.0
    if radius == 0:
        stats = {
            "radius": 0,
            "n_ot_voxels": 0,
            "n_solved": 0,
            "n_skipped_onehot": int((w.detach().float().cpu().numpy().max(axis=-1) >= 1.0 - 1e-3).sum()),
            "mean_source_shift_vox": 0.0,
            "mean_barycenter_support_shift_vox": 0.0,
            "non_identity_rate": 0.0,
            "cross_label_frac": 0.0,
            "cross_label_denom": 0,
            "rms_vs_blend": 0.0,
            "rel_rms_vs_blend": 0.0,
            "sigma_x": sx,
            "sigma_v": sv,
            "init": str(init),
            "rms_name": "rms",
        }
        return blend, stats

    offsets = neighborhood_offsets(radius)
    t = offsets.shape[0]
    gathered = _gather_neighborhood(vel, offsets)
    rel = torch.as_tensor(offsets, device=device, dtype=dtype) / sx
    u = gathered / sv
    rel_k = rel.T[None, :, :, None, None, None].expand(k, spatial_dim, t, x, y, z)
    feat = torch.cat([rel_k, u], dim=1)
    feat = feat.permute(3, 4, 5, 0, 2, 1).contiguous()
    w_np = w.detach().float().cpu().numpy()
    feat_np = feat.detach().float().cpu().numpy()
    argmax = w_np.argmax(axis=-1)
    mixed = w_np.max(axis=-1) < 1.0 - 1e-3
    n_skipped = int((~mixed).sum())
    if solve_indices is not None:
        idxs = np.asarray(solve_indices, dtype=np.int64)
        if idxs.ndim != 2 or idxs.shape[1] != 3:
            raise ValueError("solve_indices must be [N,3]")
    else:
        idxs = np.argwhere(mixed)
        if max_voxels is not None and idxs.shape[0] > max_voxels:
            pick = np.linspace(0, idxs.shape[0] - 1, max_voxels).astype(np.int64)
            idxs = idxs[pick]

    out = blend.detach().float().cpu().numpy().copy()
    blend_np = blend.detach().float().cpu().numpy()
    source_shifts: list[float] = []
    bary_shifts: list[float] = []
    center_source_shifts: list[float] = []
    center_bary_shifts: list[float] = []
    non_id = 0
    n_assign = 0
    cross = 0
    cross_den = 0
    jstar_hist = np.zeros(t, dtype=np.int64)
    center_abs = []
    n_identity_vox = 0
    n_solved = 0

    for ix, iy, iz in idxs:
        ix, iy, iz = int(ix), int(iy), int(iz)
        if not mixed[ix, iy, iz]:
            continue
        n_solved += 1
        sup = feat_np[ix, iy, iz]
        ww = w_np[ix, iy, iz]
        zsup, perms, z0 = hungarian_barycenter_with_stats(
            sup, ww, max_iter=max_iter, init=init
        )
        i0 = center_support_index(zsup, spatial_dim=spatial_dim)
        jstar_hist[i0] += 1
        v_ot = zsup[i0, spatial_dim:] * sv
        out[:, ix, iy, iz] = v_ot
        center_abs.append(float(np.sqrt(np.mean((v_ot - blend_np[:, ix, iy, iz]) ** 2))))
        slot_id = True
        for ki in range(k):
            if ww[ki] < 1e-12:
                continue
            perm = perms[ki]
            for j in range(t):
                pj = int(perm[j])
                n_assign += 1
                if pj != j:
                    non_id += 1
                    slot_id = False
                dsrc = float(np.linalg.norm(offsets[pj] - offsets[j]))
                source_shifts.append(dsrc)
                db = float(np.linalg.norm(zsup[j, :spatial_dim] * sx - offsets[j]))
                bary_shifts.append(db)
                if j == i0:
                    center_source_shifts.append(dsrc)
                    center_bary_shifts.append(db)
                ox, oy, oz = offsets[j]
                nx, ny, nz = ix + int(ox), iy + int(oy), iz + int(oz)
                px, py, pz = ix + int(offsets[pj][0]), iy + int(offsets[pj][1]), iz + int(offsets[pj][2])
                src_in = 0 <= nx < x and 0 <= ny < y and 0 <= nz < z
                dst_in = 0 <= px < x and 0 <= py < y and 0 <= pz < z
                if not (src_in and dst_in):
                    continue
                cross_den += 1
                if argmax[px, py, pz] != argmax[nx, ny, nz]:
                    cross += 1
        if slot_id:
            n_identity_vox += 1

    solved_mask = np.zeros((x, y, z), dtype=bool)
    for ix, iy, iz in idxs:
        solved_mask[int(ix), int(iy), int(iz)] = True
    if n_solved:
        diff = out - blend_np
        rms_abs = float(np.sqrt(np.mean(diff[:, solved_mask] ** 2)))
        rms_b = float(np.sqrt(np.mean(blend_np[:, solved_mask] ** 2)))
        rel = rms_abs / max(rms_b, 1e-8)
        center_mean_abs = float(np.mean(center_abs))
        center_mean_rel = center_mean_abs / max(rms_b, 1e-8)
    else:
        rms_abs = 0.0
        rms_b = float(np.sqrt(np.mean(blend_np**2)))
        rel = 0.0
        center_mean_abs = 0.0
        center_mean_rel = 0.0

    def _m(xs):
        return float(np.mean(xs)) if xs else 0.0

    stats = {
        "radius": int(radius),
        "n_ot_voxels": int(idxs.shape[0]),
        "n_solved": int(n_solved),
        "n_mixed": int(mixed.sum()),
        "n_skipped_onehot": n_skipped,
        "n_identity_voxels": int(n_identity_vox),
        "mean_source_shift_vox": _m(source_shifts),
        "median_source_shift_vox": float(np.median(source_shifts)) if source_shifts else 0.0,
        "p95_source_shift_vox": float(np.percentile(source_shifts, 95)) if source_shifts else 0.0,
        "mean_barycenter_support_shift_vox": _m(bary_shifts),
        "mean_center_source_shift_vox": _m(center_source_shifts),
        "mean_center_barycenter_shift_vox": _m(center_bary_shifts),
        "non_identity_rate": float(non_id / max(n_assign, 1)),
        "cross_label_frac": float(cross / max(cross_den, 1)),
        "cross_label_denom": int(cross_den),
        "rms_vs_blend": rms_abs,
        "rel_rms_vs_blend": rel,
        "rms_blend_solved": rms_b,
        "center_mean_abs_vs_blend": center_mean_abs,
        "center_mean_rel_vs_blend": center_mean_rel,
        "jstar_hist": jstar_hist.tolist(),
        "sigma_x": sx,
        "sigma_v": sv,
        "neighborhood": int(t),
        "init": str(init),
        "max_iter": int(max_iter),
        "rms_name": "rms",
        "identity_matching": bool(n_solved == 0 or (non_id == 0 and n_solved == n_identity_vox)),
    }
    fused = torch.as_tensor(out, device=device, dtype=dtype)
    return fused, stats
