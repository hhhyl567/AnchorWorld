"""Fixed-support residual / velocity OT barycenter (candidate, not a paper claim).

Spatial slots r_j stay on the neighborhood grid; only residual/feature vectors u_j
are updated. Center readout is the fixed origin slot j0, never a global mean.
"""
from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def neighborhood_offsets(radius: int, dim: int = 3) -> np.ndarray:
    if radius < 0:
        raise ValueError("radius must be >= 0")
    rng = range(-radius, radius + 1)
    if dim == 1:
        return np.array([[i] for i in rng], dtype=np.float64)
    if dim != 3:
        raise ValueError("dim must be 1 or 3")
    return np.array(list(product(rng, rng, rng)), dtype=np.float64)


def center_slot_index(offsets: np.ndarray) -> int:
    nrm = np.linalg.norm(offsets, axis=1)
    m = nrm.min()
    cands = np.flatnonzero(np.isclose(nrm, m, atol=1e-12, rtol=0.0))
    return int(cands.min())


def assignment_objective(
    feats: np.ndarray,
    weights: np.ndarray,
    offsets: np.ndarray,
    u: np.ndarray,
    perms: Sequence[np.ndarray],
    *,
    beta: float,
    ell: float,
    scale: float,
) -> float:
    """feats [K,M,C], u [M,C]. Uses last-update permutations."""
    k, m, _ = feats.shape
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    s2 = max(float(scale) ** 2, 1e-16)
    ell2 = max(float(ell) ** 2, 1e-16)
    acc = 0.0
    for ki in range(k):
        if w[ki] < 1e-12:
            continue
        perm = np.asarray(perms[ki], dtype=np.int64)
        spa = np.sum((offsets - offsets[perm]) ** 2, axis=1) / ell2
        res = np.sum((u - feats[ki, perm]) ** 2, axis=1) / s2
        acc += w[ki] * float(np.mean(beta * spa + res))
    return acc


def identity_perms(m: int, k: int) -> list[np.ndarray]:
    return [np.arange(m, dtype=np.int64) for _ in range(k)]


def _cost_matrix(
    u: np.ndarray,
    feat_k: np.ndarray,
    offsets: np.ndarray,
    beta: float,
    ell: float,
    scale: float,
) -> np.ndarray:
    s2 = max(float(scale) ** 2, 1e-16)
    ell2 = max(float(ell) ** 2, 1e-16)
    dr = offsets[:, None, :] - offsets[None, :, :]
    spa = np.sum(dr * dr, axis=2) / ell2
    du = u[:, None, :] - feat_k[None, :, :]
    res = np.sum(du * du, axis=2) / s2
    return beta * spa + res


def fixed_support_barycenter(
    feats: np.ndarray,
    weights: np.ndarray,
    offsets: np.ndarray,
    *,
    beta: float = 1.0,
    ell: float = 1.0,
    scale: float = 1.0,
    max_iter: int = 8,
    init: str | int = "mean",
) -> dict:
    """feats [K,M,C] → u [M,C] with last-update perms.

    ``init``: ``mean`` (identity-slot weighted mean), ``max_anchor``, or int.
    """
    feats = np.asarray(feats, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    k, m, c = feats.shape
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    if init == "mean":
        u = np.tensordot(w, feats, axes=(0, 0))
    elif init == "max_anchor":
        u = np.array(feats[int(np.argmax(w))], dtype=np.float64, copy=True)
    elif isinstance(init, (int, np.integer)):
        u = np.array(feats[int(init)], dtype=np.float64, copy=True)
    else:
        raise ValueError(f"unknown init {init!r}")
    u_init = u.copy()
    perms = identity_perms(m, k)
    obj_init = assignment_objective(
        feats, w, offsets, u, perms, beta=beta, ell=ell, scale=scale
    )
    obj_hist: list[float] = []
    last_stable = True
    n_iter = 0
    for it in range(int(max_iter)):
        n_iter = it + 1
        new_perms: list[np.ndarray] = []
        for ki in range(k):
            if w[ki] < 1e-12:
                new_perms.append(np.arange(m, dtype=np.int64))
                continue
            cost = _cost_matrix(u, feats[ki], offsets, beta, ell, scale)
            r, col = linear_sum_assignment(np.maximum(cost, 0.0))
            perm = np.empty(m, dtype=np.int64)
            perm[r] = col
            new_perms.append(perm)
        u_new = np.zeros_like(u)
        for ki in range(k):
            if w[ki] < 1e-12:
                continue
            u_new += w[ki] * feats[ki, new_perms[ki]]
        obj = assignment_objective(
            feats, w, offsets, u_new, new_perms, beta=beta, ell=ell, scale=scale
        )
        last_stable = all(np.array_equal(a, b) for a, b in zip(perms, new_perms))
        perms = new_perms
        u = u_new
        obj_hist.append(obj)
        if last_stable:
            break
        if not np.isfinite(obj):
            break
    id_perms = identity_perms(m, k)
    u_id = np.tensordot(w, feats, axes=(0, 0))
    obj_identity = assignment_objective(
        feats, w, offsets, u_id, id_perms, beta=beta, ell=ell, scale=scale
    )
    j0 = center_slot_index(offsets)
    return {
        "u": u,
        "u_init": u_init,
        "perms": perms,
        "obj_hist": obj_hist,
        "obj_init": float(obj_init),
        "n_iter": n_iter,
        "stable": bool(last_stable),
        "obj_identity": float(obj_identity),
        "obj_final": float(obj_hist[-1] if obj_hist else obj_init),
        "j0": j0,
        "u_center": u[j0].copy(),
        "u_mean": u.mean(axis=0),
        "nan": bool(not np.isfinite(u).all() or not np.isfinite(obj_hist[-1])),
    }


def apply_cfg(v: np.ndarray, v0: np.ndarray, strength: float, enabled: bool) -> np.ndarray:
    if not enabled or strength <= 0:
        return v
    return (1.0 + float(strength)) * v - float(strength) * v0


def source_shifts(offsets: np.ndarray, perm: np.ndarray) -> np.ndarray:
    return np.linalg.norm(offsets[perm] - offsets, axis=1)
