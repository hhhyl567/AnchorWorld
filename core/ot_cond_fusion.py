"""Optimal-transport condition fusion (AnchorWorld OT method).

Free-support Wasserstein-2 barycenter over anchor condition tokens:

    ν* = argmin_ν Σ_k w_k W_2²(μ_k, ν)

Each μ_k is the empirical measure of tokens in C_k ∈ R^{T×D}.
The barycenter support {z_j} forms C^{OT} ∈ R^{T×D} used as the sole
cross-attention Key/Value for a window (scheme A).

One-hot windows skip OT and reuse the raw anchor cond.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _as_weights(weights: Sequence[float] | np.ndarray, K: int) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape[0] != K:
        raise ValueError(f"weights length {w.shape[0]} != K={K}")
    s = float(w.sum())
    if s < 1e-12:
        raise ValueError("weights sum to ~0")
    return w / s


def _pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between rows of a [N,D] and b [M,D]."""
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    return np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0)


def ot_plan_hungarian(cost: np.ndarray) -> np.ndarray:
    """Exact uniform OT plan via Hungarian matching. cost [T,T] → π [T,T]."""
    t = cost.shape[0]
    if cost.shape != (t, t):
        raise ValueError(f"Hungarian OT expects square cost, got {cost.shape}")
    r, c = linear_sum_assignment(cost)
    pi = np.zeros((t, t), dtype=np.float64)
    pi[r, c] = 1.0 / t
    return pi


def ot_plan_sinkhorn(
    cost: np.ndarray,
    *,
    epsilon: float = 0.05,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> np.ndarray:
    """Entropic OT (Sinkhorn) between two uniform measures on T points."""
    t = cost.shape[0]
    if cost.shape[0] != cost.shape[1]:
        raise ValueError(f"Sinkhorn expects square cost, got {cost.shape}")
    # Scale epsilon relative to median cost for stability across feature dims.
    med = float(np.median(cost))
    eps = max(epsilon * max(med, 1e-8), 1e-8)
    log_K = -cost / eps
    # Log-domain Sinkhorn for better numerical stability.
    log_u = np.zeros(t, dtype=np.float64)
    log_v = np.zeros(t, dtype=np.float64)
    log_a = np.full(t, -np.log(t), dtype=np.float64)
    log_b = np.full(t, -np.log(t), dtype=np.float64)

    def _logsumexp(x, axis):
        m = np.max(x, axis=axis, keepdims=True)
        return np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True) + 1e-300) + m

    for _ in range(max_iter):
        log_u_prev = log_u
        log_u = log_a - _logsumexp(log_K + log_v[None, :], axis=1).ravel()
        log_v = log_b - _logsumexp(log_K + log_u[:, None], axis=0).ravel()
        if float(np.max(np.abs(np.exp(log_u) - np.exp(log_u_prev)))) < tol:
            break
    pi = np.exp(log_u[:, None] + log_K + log_v[None, :])
    # Renormalize tiny drift.
    pi = pi / pi.sum() * 1.0  # total mass 1; each side should be 1/t
    # Enforce exact row/col means softly via one more scaling
    pi = pi * ((1.0 / t) / np.maximum(pi.sum(axis=1, keepdims=True), 1e-16))
    pi = pi * ((1.0 / t) / np.maximum(pi.sum(axis=0, keepdims=True), 1e-16))
    return pi


def barycentric_map(pi: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Map source supports via plan π: out[i] = Σ_j π[i,j]/a[i] · target[j]."""
    a = pi.sum(axis=1, keepdims=True)
    return (pi @ target) / np.maximum(a, 1e-16)


def free_support_w2_barycenter(
    supports: np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    max_iter: int = 20,
    method: str = "auto",
    sinkhorn_epsilon: float = 0.05,
    tol: float = 1e-5,
    z_init: np.ndarray | None = None,
) -> np.ndarray:
    """Compute free-support W2 barycenter of K empirical token measures.

    Args:
        supports: [K, T, D] token tensors (one empirical measure per anchor)
        weights: length-K spatial mixture weights (normalized internally)
        max_iter: free-support outer iterations
        method: ``hungarian`` | ``sinkhorn`` | ``auto`` (hungarian if T≤128)
        sinkhorn_epsilon: relative entropic regularization
        tol: stop when mean support movement < tol * feature rms

    Returns:
        Z [T, D] barycenter support points.
    """
    x = np.asarray(supports, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"supports must be [K,T,D], got {x.shape}")
    K, T, D = x.shape
    w = _as_weights(weights, K)

    # One-hot / near-one-hot → return that support (no OT).
    k_max = int(np.argmax(w))
    if w[k_max] >= 1.0 - 1e-6:
        return x[k_max].copy()

    if method == "auto":
        method = "hungarian" if T <= 128 else "sinkhorn"
    if method not in ("hungarian", "sinkhorn"):
        raise ValueError(f"unknown OT method {method}")

    if K == 2 and method == "hungarian" and max_iter > 0:
        # For two uniform measures, McCann interpolation along their optimal
        # coupling is the exact free-support barycenter for every weight.
        rows, cols = linear_sum_assignment(_pairwise_sq_dists(x[0], x[1]))
        perm = np.empty(T, dtype=np.int64)
        perm[rows] = cols
        return (w[0] * x[0] + w[1] * x[1, perm]).astype(np.float32)

    # Linear token average, or a previous barycenter (Wukong sequential init).
    if z_init is None:
        z = np.tensordot(w, x, axes=(0, 0))  # [T, D]
    else:
        z = np.asarray(z_init, dtype=np.float64)
        if z.shape != (T, D):
            raise ValueError(f"z_init must be {(T, D)}, got {z.shape}")
    feat_rms = float(np.sqrt(np.mean(z * z)) + 1e-8)

    for _ in range(max_iter):
        z_new = np.zeros_like(z)
        for k in range(K):
            if w[k] < 1e-12:
                continue
            cost = _pairwise_sq_dists(z, x[k])
            if method == "hungarian":
                pi = ot_plan_hungarian(cost)
            else:
                pi = ot_plan_sinkhorn(cost, epsilon=sinkhorn_epsilon)
            z_new += w[k] * barycentric_map(pi, x[k])
        move = float(np.mean(np.linalg.norm(z_new - z, axis=1)))
        z = z_new
        if move < tol * feat_rms:
            break
    return z.astype(np.float32)


def fuse_cond_ot(
    conds: torch.Tensor | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    max_iter: int = 20,
    method: str = "auto",
    sinkhorn_epsilon: float = 0.05,
    one_hot_eps: float = 1.0 - 1e-3,
    z_init: np.ndarray | None = None,
) -> torch.Tensor:
    """Fuse stacked anchor conds into a single OT condition ``[1, T, C]``.

    Args:
        conds: ``[K, T, C]`` (or ``[K, 1, T, C]`` — squeezed)
        weights: length-K mixture weights
        one_hot_eps: if max(w) ≥ this, skip OT and return that cond
    """
    if isinstance(conds, torch.Tensor):
        device = conds.device
        dtype = conds.dtype
        arr = conds.detach().float().cpu().numpy()
    else:
        device = torch.device("cpu")
        dtype = torch.float32
        arr = np.asarray(conds, dtype=np.float64)

    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 3:
        raise ValueError(f"conds must be [K,T,C], got {arr.shape}")

    K = arr.shape[0]
    w = _as_weights(weights, K)
    k_max = int(np.argmax(w))
    if float(w[k_max]) >= one_hot_eps:
        out = arr[k_max]
    else:
        out = free_support_w2_barycenter(
            arr,
            w,
            max_iter=max_iter,
            method=method,
            sinkhorn_epsilon=sinkhorn_epsilon,
            z_init=z_init,
        )

    return torch.as_tensor(out, device=device, dtype=dtype).unsqueeze(0)


def precompute_window_ot_conds(
    conds_ktc: torch.Tensor,
    windows: Sequence,
    anchors_planar: Sequence[Sequence[float]],
    sigma_planar: float,
    *,
    voxel_to_world: float = 1.0,
    planar_axes: tuple[int, int] = (0, 1),
    one_hot_at_anchors: bool = True,
    anchor_ids: Sequence[str] | None = None,
    anchor_grid_positions: dict[str, tuple[int, int]] | None = None,
    ot_kwargs: dict | None = None,
    sequential_init: str | None = None,
    spatial: dict | None = None,
    token_linear: bool = False,
) -> list[torch.Tensor]:
    """Scheme A: one ``C_m^{OT}`` ``[1,T,C]`` per window from center weights.

    ``sequential_init="bottom"`` walks grid row ``iy=0`` in increasing ``ix``
    and warm-starts each barycenter from the previous window on that row.

    ``token_linear=True`` is a diagnostic arithmetic token mix (no OT),
    sharing the exact same window weights and downstream sampling path.
    """
    from core.anchorworld.anchor_weights import (
        anchor_gaussian_weights,
        anchor_index_for_window,
    )

    ax0, ax1 = planar_axes
    ot_kwargs = dict(ot_kwargs or {})
    n = len(windows)

    if token_linear and (spatial is not None or sequential_init):
        raise ValueError("token_linear cannot use spatial OT or sequential init")

    if spatial is not None:
        import json
        from pathlib import Path
        from core.spatial_ot_barycenter import solve_spatial_barycenters

        if one_hot_at_anchors or sequential_init:
            raise ValueError("spatial OT requires no anchor pinning or sequential init")
        if ot_kwargs.get("method", "auto") not in ("auto", "hungarian"):
            raise ValueError("spatial OT currently uses exact Hungarian assignments")
        arr = conds_ktc.detach().float().cpu().numpy()
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:, 0]
        weights = np.stack([anchor_gaussian_weights(
            [win.center[ax0] * voxel_to_world, win.center[ax1] * voxel_to_world],
            anchors_planar, sigma=sigma_planar) for win in windows])
        positions = [tuple(win.grid_index) for win in windows]
        edges = [(a, b) for a in range(n) for b in range(a+1, n)
                 if sum(abs(i-j) for i, j in zip(positions[a], positions[b])) == 1]
        init_mode = spatial.get("init", "linear")
        if init_mode not in ("linear", "independent"):
            raise ValueError("spatial OT init must be linear or independent")
        init = None
        if init_mode == "independent":
            init = np.stack([free_support_w2_barycenter(arr, ww, **ot_kwargs)
                             for ww in weights])
        z, report = solve_spatial_barycenters(
            arr, weights, edges, strength=float(spatial.get("strength", 0.25)),
            max_iter=int(spatial.get("max_iter", 30)),
            tol=float(spatial.get("tol", 1e-6)), init=init)
        report.update(init=init_mode, weights=weights.tolist(), positions=positions)
        if spatial.get("diagnostics_path"):
            path = Path(spatial["diagnostics_path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2))
        print(f"[spatial_ot] lambda={report['strength']} iterations={report['iterations']} "
              f"objective={report['trace'][0]['total']:.6g}->{report['trace'][-1]['total']:.6g}")
        return [torch.as_tensor(zz, device=conds_ktc.device,
                               dtype=conds_ktc.dtype).unsqueeze(0) for zz in z]

    def _one(win, z_init: np.ndarray | None) -> torch.Tensor:
        ai = None
        if one_hot_at_anchors and anchor_ids and anchor_grid_positions:
            ai = anchor_index_for_window(win, anchor_ids, anchor_grid_positions)
        if ai is not None:
            w = np.zeros(conds_ktc.shape[0], dtype=np.float64)
            w[ai] = 1.0
        else:
            cp = [
                win.center[ax0] * voxel_to_world,
                win.center[ax1] * voxel_to_world,
            ]
            w = anchor_gaussian_weights(cp, anchors_planar, sigma=sigma_planar)
        if token_linear:
            arr = conds_ktc.detach().float().cpu().numpy()
            if arr.ndim == 4 and arr.shape[1] == 1:
                arr = arr[:, 0]
            mixed = np.tensordot(w, arr.astype(np.float64), axes=(0, 0))
            return torch.as_tensor(mixed, device=conds_ktc.device,
                                   dtype=conds_ktc.dtype).unsqueeze(0)
        kwargs = dict(ot_kwargs)
        if z_init is not None:
            kwargs["z_init"] = z_init
        return fuse_cond_ot(conds_ktc, w, **kwargs)

    if sequential_init not in (None, "", "bottom"):
        raise ValueError(f"unknown sequential_init {sequential_init!r}")
    out: list[torch.Tensor | None] = [None] * n
    chain = [i for i, win in enumerate(windows) if sequential_init == "bottom" and int(win.grid_index[1]) == 0]
    rest = [i for i in range(n) if i not in set(chain)]
    chain.sort(key=lambda i: int(windows[i].grid_index[0]))
    for i in rest:
        out[i] = _one(windows[i], None)
    prev: np.ndarray | None = None
    for i in chain:
        out[i] = _one(windows[i], prev)
        prev = out[i][0].detach().float().cpu().numpy()
    return out  # type: ignore[return-value]


__all__ = [
    "barycentric_map",
    "free_support_w2_barycenter",
    "fuse_cond_ot",
    "ot_plan_hungarian",
    "ot_plan_sinkhorn",
    "precompute_window_ot_conds",
]
