"""Graph-coupled uniform W2 barycenters, exact assignments and sparse solves.

Experimental condition-space objective; no guarantee of output geometry quality.
All edges are undirected, unit weight and counted once. No anchor pinning.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from core.ot_cond_fusion import _pairwise_sq_dists


def solve_spatial_barycenters(supports, weights, edges, *, strength=0.25,
                             max_iter=30, tol=1e-6, init=None):
    """Minimize sum_mk w_mk W2²(mu_k,nu_m)+strength*sum_edges W2².

    supports: K,T,D; weights: M,K; init: M,T,D (linear by default).
    Returns float32 supports and a JSON-serializable objective trace.
    """
    x = np.asarray(supports, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 3 or w.ndim != 2 or w.shape[1] != x.shape[0]:
        raise ValueError("expected supports K,T,D and weights M,K")
    if not np.isfinite(x).all() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("finite supports and nonnegative finite weights required")
    if (w.sum(1) <= 0).any():
        raise ValueError("each window needs positive total weight")
    if not np.isfinite(strength) or strength < 0 or max_iter < 1 or tol <= 0:
        raise ValueError("invalid strength/max_iter/tol")
    w = w / w.sum(1, keepdims=True)
    m_count, k_count = w.shape
    _, t_count, dim = x.shape
    edge_list = [tuple(sorted((int(a), int(b)))) for a, b in edges]
    if len(set(edge_list)) != len(edge_list) or any(
        a < 0 or b >= m_count or a == b for a, b in edge_list
    ):
        raise ValueError("edges must be unique undirected window pairs")
    z = np.einsum("mk,ktd->mtd", w, x) if init is None else np.array(init, dtype=np.float64, copy=True)
    if z.shape != (m_count, t_count, dim) or not np.isfinite(z).all():
        raise ValueError("invalid initial supports")

    def match(a, b):
        rows, cols = linear_sum_assignment(_pairwise_sq_dists(a, b))
        perm = np.empty(t_count, dtype=np.int64)
        perm[rows] = cols
        return perm

    def assignments(current):
        rhs = np.zeros_like(current)
        data = 0.0
        for m in range(m_count):
            for k in range(k_count):
                if w[m, k] == 0:
                    continue
                target = x[k, match(current[m], x[k])]
                rhs[m] += w[m, k] * target
                data += w[m, k] * float(np.square(current[m] - target).sum() / t_count)
        links, spatial = [], 0.0
        for a, b in edge_list:
            perm = match(current[a], current[b])
            links.append((a, b, perm))
            spatial += float(np.square(current[a] - current[b, perm]).sum() / t_count)
        return rhs, links, {"data": data, "spatial": spatial,
                            "total": data + strength * spatial}

    if strength == 0:
        from core.ot_cond_fusion import free_support_w2_barycenter

        initial = z
        data_initial = 0.0
        for m in range(m_count):
            for k in range(k_count):
                if w[m, k] > 0:
                    matched = x[k, match(initial[m], x[k])]
                    data_initial += w[m, k] * float(np.square(initial[m] - matched).sum() / t_count)
        z = np.stack([
            free_support_w2_barycenter(
                x, w[m], method="hungarian", max_iter=max_iter, tol=tol
            ) for m in range(m_count)
        ]).astype(np.float64)
        data_final = 0.0
        for m in range(m_count):
            for k in range(k_count):
                if w[m, k] > 0:
                    matched = x[k, match(z[m], x[k])]
                    data_final += w[m, k] * float(np.square(z[m] - matched).sum() / t_count)
        move = float(np.linalg.norm(z - initial) / max(np.linalg.norm(initial), 1e-12))
        return z.astype(np.float32), {
            "strength": strength, "edges": len(edge_list), "windows": m_count,
            "tokens": t_count, "iterations": 1, "converged": True,
            "independent": True,
            "trace": [
                {"iteration": 0, "data": data_initial, "spatial": 0.0, "total": data_initial},
                {"iteration": 1, "relative_move": move, "data": data_final, "spatial": 0.0, "total": data_final},
            ],
        }

    rhs, links, metrics = assignments(z)
    trace = [{"iteration": 0, **metrics}]
    size = m_count * t_count
    for iteration in range(1, max_iter + 1):
        diagonal = np.ones(size)
        rows, cols, values = [], [], []
        for a, b, perm in links:
            aa = a * t_count + np.arange(t_count)
            bb = b * t_count + perm
            diagonal[aa] += strength
            diagonal[bb] += strength
            rows.extend(aa); cols.extend(bb); values.extend([-strength] * t_count)
            rows.extend(bb); cols.extend(aa); values.extend([-strength] * t_count)
        rows.extend(range(size)); cols.extend(range(size)); values.extend(diagonal)
        matrix = coo_matrix((values, (rows, cols)), shape=(size, size)).tocsc()
        updated = splu(matrix).solve(rhs.reshape(size, dim)).reshape(z.shape)
        move = float(np.linalg.norm(updated-z) / max(np.linalg.norm(z), 1e-12))
        z = updated
        rhs, links, metrics = assignments(z)
        trace.append({"iteration": iteration, "relative_move": move, **metrics})
        if move < tol:
            break
    return z.astype(np.float32), {"strength": strength, "edges": len(edge_list),
        "windows": m_count, "tokens": t_count, "iterations": iteration,
        "converged": move < tol, "trace": trace}
