"""Strict Eq.2–4 world Multidiffusion for TRELLIS SS + SLAT.

At every rectified-flow step:
  ṽ(x) = Σ_k w_k(x) · [ Σ_{j∈A(x)} W(x−c_j) v_{t,j}(x|y_k) / Σ_j W ]
then Euler: s ← s − Δt · ṽ.

SS uses a shared dense world latent (conv decoder accepts arbitrary size).
SLAT uses a shared world SparseTensor; each window remaps coords to local [0,64).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from core import _env  # noqa: F401
from core.k_cond_sampler import stack_conds

from .anchor_weights import (
    anchor_index_for_window,
    one_hot_anchor_field,
    planar_anchor_weight_field,
    voxel_planar_coords,
    window_center_weight_field,
)
from .latent_fusion import gaussian_window_kernel_3d
from .window_grid import WindowSpec


def _nearby_planar_windows(
    win: WindowSpec,
    windows: Sequence[WindowSpec],
) -> list[WindowSpec]:
    """Return the at-most 3x3 planar neighborhood around ``win``.

    Windows tile the voxel ground plane (grid axes ix, iy); voxel z is the
    single vertical layer.  In PLY output ix→x and iy→z, so only immediate
    lattice neighbors (sharing the z layer) can overlap a decoded tile.
    Keeping this lookup local avoids an O(num_windows) pass over every
    decoded Gaussian in large worlds.
    """
    ix0, iy0, _iz0 = win.grid_index
    return [
        other
        for other in windows
        if other.grid_index[2] == _iz0
        and abs(other.grid_index[0] - ix0) <= 1
        and abs(other.grid_index[1] - iy0) <= 1
    ]


def _soft_voronoi_planar_weights(
    vx: np.ndarray,
    vz: np.ndarray,
    win: WindowSpec,
    windows: Sequence[WindowSpec],
    *,
    stride: float,
    tile_span: float,
    temperature: float,
) -> np.ndarray:
    """Partition-of-unity overlap weights for decoded Gaussian centers.

    Only windows whose tile support contains a point enter its softmax.  This
    keeps world borders fully opaque.  Unlike a pairwise self-vs-nearest
    sigmoid, the weights also sum to one at four-window junctions instead of
    assigning 0.5 to all four copies.
    """
    if tile_span <= 0:
        raise ValueError("tile_span must be > 0")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    x = np.asarray(vx, dtype=np.float64)
    z = np.asarray(vz, dtype=np.float64)
    # PLY frame after correct placement (§0.22): decoder planar-y is negated
    # into PLY z, then offset by tz=-iy*stride. Window centers therefore sit
    # at (ix*stride, -iy*stride) in PLY (x, z).
    ix0, iy0, _ = win.grid_index
    cx0 = float(ix0) * stride
    cz0 = -float(iy0) * stride
    dx0 = (x - cx0) / tile_span
    dz0 = (z - cz0) / tile_span
    d2_self = dx0 * dx0 + dz0 * dz0

    # Work relative to the self score, which is both stable and makes the self
    # contribution exactly one in the denominator.
    denom = np.ones_like(d2_self, dtype=np.float64)
    half = 0.5 * tile_span + max(abs(tile_span), 1.0) * 1e-6
    for other in _nearby_planar_windows(win, windows):
        if other.index == win.index:
            continue
        ix, iy, _ = other.grid_index
        cx = float(ix) * stride
        cz = -float(iy) * stride
        covers = (np.abs(x - cx) <= half) & (np.abs(z - cz) <= half)
        if not np.any(covers):
            continue
        dx = (x - cx) / tile_span
        dz = (z - cz) / tile_span
        d2 = dx * dx + dz * dz
        relative = np.exp(np.clip((d2_self - d2) / temperature, -60.0, 60.0))
        denom += np.where(covers, relative, 0.0)
    return (1.0 / denom).astype(np.float64)


def _hard_voronoi_planar_mask(
    vx: np.ndarray,
    vz: np.ndarray,
    win: WindowSpec,
    windows: Sequence[WindowSpec],
    *,
    stride: float,
    tile_span: float,
) -> np.ndarray:
    """Select this window's output-space core; lower index wins exact ties."""
    if tile_span <= 0:
        raise ValueError("tile_span must be > 0")
    x = np.asarray(vx, dtype=np.float64)
    z = np.asarray(vz, dtype=np.float64)
    ix0, iy0, _ = win.grid_index
    dx0 = (x - float(ix0) * stride) / tile_span
    dz0 = (z + float(iy0) * stride) / tile_span
    d2_self = dx0 * dx0 + dz0 * dz0
    keep = np.ones_like(d2_self, dtype=bool)
    for other in _nearby_planar_windows(win, windows):
        if other.index == win.index:
            continue
        ix, iy, _ = other.grid_index
        dx = (x - float(ix) * stride) / tile_span
        dz = (z + float(iy) * stride) / tile_span
        d2 = dx * dx + dz * dz
        # A deterministic tie break guarantees no duplicate output exactly on
        # core boundaries.
        if other.index < win.index:
            keep &= d2_self < d2
        else:
            keep &= d2_self <= d2
    return keep


def _crossfade_opacity_logits(
    opacity_logits: np.ndarray,
    weights: np.ndarray,
    *,
    min_opacity: float = 0.0,
    mode: str = "multiply",
) -> tuple[np.ndarray, np.ndarray]:
    """Apply window weights in probability space and return logits + keep mask.

    Modes:
      - ``multiply``: ``p_j = p * w_j``.  With two copies at a seam (w=0.5
        each) the *combined* coverage is ``1-(1-p/2)^2 ≈ p - p^2/4``; for the
        near-saturated terrain gaussians (p≈1) it drops to 0.75, which renders
        as the regular stride-period dark band over every core boundary.
      - ``coverage``: ``p_j = 1 - (1-p)^w_j`` (probability-OR split).  Because
        the soft-Voronoi weights form a partition of unity (Σ_j w_j = 1), the
        copies recombine to exactly the original coverage:
        ``1 - Π_j (1-p_j) = 1 - (1-p)^{Σw} = p`` — seam bands disappear while
        each individual copy stays sub-saturated for the renderer.
    """
    if not (0.0 <= min_opacity < 1.0):
        raise ValueError("min_opacity must be in [0, 1)")
    op = np.asarray(opacity_logits, dtype=np.float64)
    weight = np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)
    if op.shape != weight.shape:
        raise ValueError("opacity_logits and weights must have the same shape")
    with np.errstate(over="ignore", invalid="ignore"):
        probability = 1.0 / (1.0 + np.exp(-op))
    probability = np.where(
        np.isfinite(probability), probability, (op > 0).astype(np.float64)
    )
    p = np.clip(probability, 1e-6, 1.0 - 1e-6)
    if mode == "multiply":
        weighted = p * weight
    elif mode == "coverage":
        # 1-(1-p)^w; protect the base for p→1 and w→0.
        weighted = 1.0 - np.power(np.clip(1.0 - p, 1e-12, 1.0), weight)
    else:
        raise ValueError(f"unknown opacity mode {mode!r} (multiply|coverage)")
    keep = weighted >= min_opacity if min_opacity > 0 else np.ones_like(weighted, dtype=bool)
    safe = np.clip(weighted, 1e-12, 1.0 - 1e-6)
    with np.errstate(divide="ignore"):
        logits = np.log(safe / (1.0 - safe))
    return logits, keep


def _t_schedule(steps: int, rescale_t: float = 1.0) -> list[tuple[float, float]]:
    t_seq = np.linspace(1.0, 0.0, steps + 1)
    t_seq = rescale_t * t_seq / (1.0 + (rescale_t - 1.0) * t_seq)
    return [(float(t_seq[i]), float(t_seq[i + 1])) for i in range(steps)]


def _ss_scale(window_size: int, ss_reso: int) -> int:
    if window_size % ss_reso != 0:
        raise ValueError(f"window_size {window_size} not divisible by SS reso {ss_reso}")
    return window_size // ss_reso


def _window_ss_slices(win: WindowSpec, scale: int) -> tuple[slice, slice, slice]:
    ox, oy, oz = win.origin
    sx = win.size // scale
    return (
        slice(ox // scale, ox // scale + sx),
        slice(oy // scale, oy // scale + sx),
        slice(oz // scale, oz // scale + sx),
    )


@torch.no_grad()
def _infer_v(sampler, model, x_t, t: float, cond, step_idx: int):
    """Conditional velocity (bypass CFG mixin)."""
    from trellis.pipelines.samplers import FlowEulerSampler

    return FlowEulerSampler._inference_model(sampler, model, x_t, t, cond, step_idx)


def blend_power_at_t(t: float, schedule: dict | None) -> float:
    """Soft→hard schedule: soft (p=1) while ``t >= t_hard``, else ``p_max``.

    Flow goes t: 1→0, so layout (high noise) stays soft; detail (low noise)
    sharpens toward nearest-anchor argmax.
    """
    if not schedule:
        return 1.0
    t_hard = float(schedule.get("t_hard", 0.5))
    p_max = float(schedule.get("p_max", 8.0))
    if p_max < 1.0:
        raise ValueError("blend_schedule.p_max must be >= 1")
    return 1.0 if float(t) >= t_hard else p_max


def sharpen_anchor_weights(w: torch.Tensor, power: float) -> torch.Tensor:
    """Raise per-anchor weights to ``power`` and renormalize on the last dim."""
    if power <= 1.0 + 1e-8:
        return w
    wp = w.clamp_min(0.0).pow(power)
    return wp / wp.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def conflict_active_at_t(t: float, cfg: dict | None) -> bool:
    """Flow t: 1→0. ``t_start=1`` is always on; smaller values are late-only."""
    if not cfg:
        return False
    return float(t) <= float(cfg.get("t_start", 1.0)) + 1e-8


def _anchor_weight_term(vel: torch.Tensor, weights: torch.Tensor, k: int) -> torch.Tensor:
    w_k = weights[..., k]
    if vel.ndim == w_k.ndim + 2:
        return vel * w_k[None, None, ...]
    if vel.ndim == w_k.ndim + 1:
        return vel * w_k.unsqueeze(-1)
    raise ValueError(f"weight rank {tuple(weights.shape)} incompatible with vel {tuple(vel.shape)}")


def conflict_aware_weights(
    velocities: Sequence[torch.Tensor],
    weights: torch.Tensor,
    *,
    strength: float,
    max_power: float = 3.0,
) -> torch.Tensor:
    """Sharpen spatial weights where per-anchor velocities disagree with consensus.

    Consensus is the current spatial mixture. Relative disagreement is
    scale-normalized so typical flow magnitudes do not collapse to one-hot.
    Identical velocities leave ``weights`` unchanged. ``max_power`` caps the
    extra sharpening (default 3, well below the old schedule p_max=8).
    """
    if strength <= 1e-8 or len(velocities) == 0:
        return weights
    K = int(weights.shape[-1])
    if K != len(velocities):
        raise ValueError(f"K={K} weights vs {len(velocities)} velocities")
    vel0 = velocities[0]
    if vel0.ndim == weights.ndim:
        reduce_dims = (vel0.ndim - 1,)
    elif vel0.ndim == weights.ndim + 1:
        reduce_dims = (0, 1)
    else:
        raise ValueError(f"weight rank {tuple(weights.shape)} incompatible with vel {tuple(vel0.shape)}")
    consensus = None
    for k, vel in enumerate(velocities):
        term = _anchor_weight_term(vel, weights, k)
        consensus = term if consensus is None else consensus + term
    cons_energy = consensus.square().mean(dim=reduce_dims).clamp_min(0.0)
    scale = torch.sqrt(cons_energy).clamp_min(1e-4)
    conflict = None
    for k, vel in enumerate(velocities):
        dist = (vel - consensus).square().mean(dim=reduce_dims).clamp_min(0.0)
        d_k = torch.sqrt(dist) / scale
        term = weights[..., k] * d_k
        conflict = term if conflict is None else conflict + term
    gate = conflict / (1.0 + conflict)
    power = (1.0 + float(strength) * gate).clamp(min=1.0, max=float(max_power))
    wp = weights.clamp_min(0.0).pow(power.unsqueeze(-1))
    return wp / wp.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def fuse_anchor_velocities(
    velocities: Sequence[torch.Tensor],
    weights: torch.Tensor,
    *,
    conflict_cfg: dict | None = None,
    t: float | None = None,
) -> torch.Tensor:
    """Convex mix of per-anchor velocities. Optional conflict reweighting."""
    w = weights
    if conflict_cfg and t is not None and conflict_active_at_t(t, conflict_cfg):
        w = conflict_aware_weights(
            velocities,
            weights,
            strength=float(conflict_cfg.get("strength", 2.0)),
            max_power=float(conflict_cfg.get("max_power", 3.0)),
        )
    fused = None
    for k, vel in enumerate(velocities):
        term = _anchor_weight_term(vel, w, k)
        fused = term if fused is None else fused + term
    if fused is None:
        raise ValueError("no velocities to fuse")
    return fused


def screen_crop_score(
    thick: float,
    n_occ: int,
    n_cols: int,
    *,
    max_thick: float,
    min_occ: int,
    min_cols: int,
) -> tuple[float, bool]:
    """Lower is better. ``ok`` means the crop passes thickness and occupancy gates.

    Empty crops (``thick`` is NaN) fail. Passing crops score 0 so the first
    acceptable draw (try 0) wins.
    """
    if thick != thick:  # NaN: no occupied columns
        thick = 1e6
    thick_bad = float(thick) > float(max_thick)
    occ_bad = int(n_occ) < int(min_occ)
    col_bad = int(n_cols) < int(min_cols)
    ok = not (thick_bad or occ_bad or col_bad)
    if ok:
        return 0.0, True
    penalty = 0.0
    if thick_bad:
        penalty += (float(thick) - float(max_thick)) * 100.0
    if occ_bad and min_occ > 0:
        penalty += (int(min_occ) - int(n_occ)) / float(min_occ)
    if col_bad and min_cols > 0:
        penalty += (int(min_cols) - int(n_cols)) / float(min_cols)
    return 10.0 + penalty, False


def _crop_occ_stats(xyz: np.ndarray, *, vertical_ax: int, thresh: float) -> tuple[float, int, int]:
    """Return (thick_frac, n_occ, n_planar_columns) for a decoded crop."""
    n_occ = int(len(xyz))
    if xyz.size == 0:
        return float("nan"), 0, 0
    others = [i for i in range(3) if i != vertical_ax]
    key = xyz[:, others[0]].astype(np.int64) * 100_000 + xyz[:, others[1]].astype(np.int64)
    n_cols = int(np.unique(key).size)
    return _column_thick_frac(xyz, vertical_ax=vertical_ax, thresh=thresh), n_occ, n_cols


def _column_thick_frac(
    xyz: np.ndarray,
    *,
    vertical_ax: int = 2,
    thresh: float = 24.0,
) -> float:
    """Fraction of planar columns whose span on ``vertical_ax`` exceeds ``thresh``."""
    if xyz.size == 0:
        return float("nan")
    others = [i for i in range(3) if i != vertical_ax]
    key = xyz[:, others[0]].astype(np.int64) * 100_000 + xyz[:, others[1]].astype(np.int64)
    order = np.argsort(key)
    ks, vs = key[order], xyz[order, vertical_ax]
    uniq, st = np.unique(ks, return_index=True)
    n_thick = 0
    for j, s in enumerate(st):
        e = st[j + 1] if j + 1 < len(st) else len(ks)
        u = np.unique(vs[s:e])
        if float(u.max() - u.min() + 1) > thresh:
            n_thick += 1
    return float(n_thick / max(len(uniq), 1))


def build_ss_ground_plane_mask(
    world_ss: tuple[int, int, int],
    anchors_planar: Sequence[Sequence[float]],
    sigma_planar: float,
    *,
    flat_anchor_indices: Sequence[int],
    min_weight: float = 0.4,
    z_lo: int = 2,
    z_hi: int = 5,
    mode: str = "ceiling",
    scale: int = 4,
    voxel_to_world: float = 1.0,
    planar_axes: tuple[int, int] = (0, 1),
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Boolean keep-mask ``[1,1,Xs,Ys,Zs]`` for flat-terrain SS columns.

    Columns where flat-anchor weight ≥ ``min_weight`` are constrained:

    - ``ceiling`` (default): keep all ``z < z_hi``; zero latent at/above ``z_hi``.
      Kills sphere priors without pinning board height (avoids desert/city split).
    - ``band``: keep only ``z ∈ [z_lo, z_hi)`` (absolute shelf; can misalign boards).

    Used by :func:`apply_ss_ground_plane` during sampling so SLAT never sees
    post-hoc-cropped sphere shells.
    """
    if not flat_anchor_indices:
        raise ValueError("flat_anchor_indices must be non-empty")
    mode_l = str(mode).lower()
    if mode_l not in ("ceiling", "band"):
        raise ValueError(f"ss_ground_plane mode must be ceiling|band, got {mode!r}")
    if mode_l == "band" and z_hi <= z_lo:
        raise ValueError(f"need z_hi > z_lo for band, got [{z_lo}, {z_hi})")
    xs, ys, zs = (int(world_ss[0]), int(world_ss[1]), int(world_ss[2]))
    if z_hi < 1 or z_hi > zs:
        raise ValueError(f"z_hi={z_hi} outside SS height {zs}")
    if mode_l == "band" and (z_lo < 0 or z_lo >= zs):
        raise ValueError(f"z_lo={z_lo} outside SS height {zs}")
    ax0, ax1 = planar_axes
    vertical_ax = [i for i in range(3) if i not in planar_axes][0]
    # SS cell centers → world voxel coords (world origin at 0).
    g0 = (np.arange(xs, dtype=np.float64) + 0.5) * float(scale)
    g1 = (np.arange(ys, dtype=np.float64) + 0.5) * float(scale)
    g2 = (np.arange(zs, dtype=np.float64) + 0.5) * float(scale)
    grids = [g0, g1, g2]
    p0, p1 = np.meshgrid(grids[ax0], grids[ax1], indexing="ij")
    planar = np.stack(
        [p0.reshape(-1) * voxel_to_world, p1.reshape(-1) * voxel_to_world],
        axis=-1,
    )
    w = planar_anchor_weight_field(planar, anchors_planar, sigma=sigma_planar)
    flat_w = w[:, list(flat_anchor_indices)].sum(axis=1).reshape(p0.shape)
    flat_col = flat_w >= float(min_weight)  # [dim0, dim1] in planar axis order

    shape_plan = (int(world_ss[ax0]), int(world_ss[ax1]))
    if flat_col.shape != shape_plan:
        raise RuntimeError(f"flat_col shape {flat_col.shape} != planar {shape_plan}")
    band = np.zeros(int(world_ss[vertical_ax]), dtype=bool)
    if mode_l == "ceiling":
        band[: int(z_hi)] = True
    else:
        band[int(z_lo) : int(z_hi)] = True

    # keep[x,y,z]=True means leave latent free. Flat columns keep only the band.
    if vertical_ax == 2 and ax0 == 0 and ax1 == 1:
        keep = np.ones((xs, ys, zs), dtype=bool)
        keep[flat_col] = band[None, :]
    else:
        if vertical_ax == 2:
            flat_vol = np.broadcast_to(flat_col[:, :, None], (xs, ys, zs))
        elif vertical_ax == 1:
            flat_vol = np.broadcast_to(flat_col[:, None, :], (xs, ys, zs))
        else:
            flat_vol = np.broadcast_to(flat_col[None, :, :], (xs, ys, zs))
        band_shape = [1, 1, 1]
        band_shape[vertical_ax] = int(world_ss[vertical_ax])
        band_b = np.broadcast_to(band.reshape(band_shape), (xs, ys, zs))
        keep = np.where(flat_vol, band_b, True)

    if device is None:
        device = torch.device("cpu")
    return torch.as_tensor(keep, device=device, dtype=torch.bool)[None, None]


def apply_ss_ground_plane(
    z: torch.Tensor,
    keep_mask: torch.Tensor,
    *,
    strength: float = 1.0,
) -> torch.Tensor:
    """Push SS latent toward empty outside the ground band (in-place safe).

    ``keep_mask`` True → leave free; False → decay latent by ``(1-strength)``.
    ``strength=1`` zeros the out-of-band latent (RePaint-style known-empty).
    """
    s = float(strength)
    if s <= 0.0:
        return z
    s = min(s, 1.0)
    # Broadcast keep_mask [1,1,X,Y,Z] over channels.
    decay = (1.0 - s) + s * keep_mask.to(dtype=z.dtype)
    return z * decay


def thin_ground_columns(
    coords: torch.Tensor,
    anchors_planar: Sequence[Sequence[float]],
    sigma_planar: float,
    *,
    thin_anchor_indices: Sequence[int],
    min_weight: float = 0.4,
    max_span: float = 16.0,
    keep_band: int = 10,
    voxel_to_world: float = 1.0,
    planar_axes: tuple[int, int] = (0, 1),
) -> torch.Tensor:
    """Drop tall SS columns in regions dominated by flat/terrain anchors.

    City / forest columns (high non-thin weights) are left alone. Used to kill
    desert/snow sphere priors that appear in OT transition windows where
    ``noise_screen`` cannot reach.
    """
    if not thin_anchor_indices or coords.numel() == 0:
        return coords
    if keep_band < 1:
        raise ValueError("keep_band must be >= 1")
    xyz = coords[:, 1:].detach().cpu().numpy().astype(np.float64)
    ax0, ax1 = planar_axes
    vertical_ax = [i for i in range(3) if i not in planar_axes][0]
    planar = np.stack(
        [xyz[:, ax0] * voxel_to_world, xyz[:, ax1] * voxel_to_world],
        axis=-1,
    )
    w = planar_anchor_weight_field(planar, anchors_planar, sigma=sigma_planar)
    thin_w = w[:, list(thin_anchor_indices)].sum(axis=1)

    others = [i for i in range(3) if i != vertical_ax]
    key = xyz[:, others[0]].astype(np.int64) * 100_000 + xyz[:, others[1]].astype(np.int64)
    order = np.argsort(key)
    ks = key[order]
    uniq, st = np.unique(ks, return_index=True)
    keep = np.ones(len(xyz), dtype=bool)
    n_thinned = 0
    for j, s in enumerate(st):
        e = st[j + 1] if j + 1 < len(st) else len(ks)
        idxs = order[s:e]
        if float(thin_w[idxs].mean()) < float(min_weight):
            continue
        zz = xyz[idxs, vertical_ax]
        span = float(zz.max() - zz.min() + 1)
        if span <= float(max_span):
            continue
        # Near-ground band: low percentile of occupied heights. Sphere equators
        # (densest mid-band) and sphere bottoms (z_min shell) both leave junk;
        # ~15th percentile hugs the diorama floor for thick blobs.
        band = int(keep_band)
        z_lo = float(np.percentile(zz, 15.0))
        drop = (zz < z_lo) | (zz > (z_lo + band - 1))
        keep[idxs[drop]] = False
        n_thinned += 1
    out = coords[torch.as_tensor(keep, device=coords.device)]
    print(
        f"[thin_ground] columns_thinned={n_thinned} "
        f"coords {int(coords.shape[0])}→{int(out.shape[0])} "
        f"(min_w={min_weight} max_span={max_span} keep_band={keep_band})"
    )
    return out


def prune_small_ss_components(
    coords: torch.Tensor,
    *,
    min_size: int = 50,
    grid: int = 5,
    stride: float = 32.0,
    size: float = 64.0,
    skip_corners: bool = True,
) -> torch.Tensor:
    """Drop tiny connected components in non-corner boards (white-hole proxy).

    Offline correlation (diag_ss_white_correlation) found ``n_small`` and
    ``n_occ`` positively associated with ``board_white``. Removing fragments
    < ``min_size`` in transition boards reduces floaty junk before SLAT.
    Corner (anchor) boards are left untouched when ``skip_corners``.
    """
    if coords.numel() == 0 or min_size <= 1:
        return coords
    xyz = coords[:, 1:].detach().cpu().numpy().astype(np.float64)
    keys = {(int(x), int(y), int(z)): i for i, (x, y, z) in enumerate(xyz[:, :3].astype(np.int64))}
    neigh = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    seen: set[tuple[int, int, int]] = set()
    keep = np.ones(len(xyz), dtype=bool)
    n_dropped = 0
    n_comp_dropped = 0
    corners = {(0, 0), (grid - 1, 0), (0, grid - 1), (grid - 1, grid - 1)} if skip_corners else set()

    def _board_of(vx: float, vy: float) -> tuple[int, int]:
        # Approximate board by window origin (half-overlap 5x5).
        ix = int(np.clip(vx // stride, 0, grid - 1))
        iy = int(np.clip(vy // stride, 0, grid - 1))
        return ix, iy

    for start in keys:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: list[tuple[int, int, int]] = []
        while stack:
            c = stack.pop()
            comp.append(c)
            for d in neigh:
                nb = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
                if nb in keys and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(comp) >= int(min_size):
            continue
        # Only prune if the component centroid sits in a non-corner board.
        cx = sum(c[0] for c in comp) / len(comp)
        cy = sum(c[1] for c in comp) / len(comp)
        if _board_of(cx, cy) in corners:
            continue
        for c in comp:
            keep[keys[c]] = False
        n_dropped += len(comp)
        n_comp_dropped += 1
    out = coords[torch.as_tensor(keep, device=coords.device)]
    print(
        f"[ss_prune_small] dropped_comp={n_comp_dropped} voxels={n_dropped} "
        f"coords {int(coords.shape[0])}→{int(out.shape[0])} (min_size={min_size})"
    )
    return out


@torch.no_grad()
def _sample_ss_crop_occ(
    pipeline,
    noise_crop: torch.Tensor,
    cond_1: torch.Tensor,
    neg_1: torch.Tensor,
    *,
    steps: int,
    cfg_strength: float,
    cfg_interval: tuple[float, float],
    rescale_t: float,
) -> torch.Tensor:
    """Decode occupancy from a single SS noise crop + one cond (native loop)."""
    flow_model = pipeline.models["sparse_structure_flow_model"]
    decoder = pipeline.models["sparse_structure_decoder"]
    sampler = pipeline.sparse_structure_sampler
    z = noise_crop
    for step_idx, (t, t_prev) in enumerate(_t_schedule(steps, rescale_t=rescale_t)):
        v = _infer_v(sampler, flow_model, z, t, cond_1, step_idx)
        if cfg_strength > 0 and cfg_interval[0] <= t <= cfg_interval[1]:
            vn = _infer_v(sampler, flow_model, z, t, neg_1, step_idx)
            v = (1.0 + cfg_strength) * v - cfg_strength * vn
        z = z - (t - t_prev) * v
    return decoder(z) > 0


@torch.no_grad()
def screen_anchor_window_noise(
    pipeline,
    z: torch.Tensor,
    windows: Sequence[WindowSpec],
    merged_cond: dict,
    *,
    one_hot_at_anchors: bool,
    anchor_ids: Sequence[str] | None,
    anchor_grid_positions: dict[str, tuple[int, int]] | None,
    seed: int,
    scale: int,
    cfg_strength: float,
    cfg_interval: tuple[float, float],
    rescale_t: float,
    screen: dict,
    planar_axes: tuple[int, int] = (0, 1),
    verbose: bool = True,
    window_ot_conds: Sequence[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Resample SS window noise until the isolated crop decodes acceptably.

    ``screen['scope']``:
      - ``anchors`` (default): only pure one-hot anchor windows, scored by thickness.
      - ``all``: every window. OT fusion uses that window's ``C_m^{OT}``; blend
        uses the nearest anchor cond. Also rejects crops that are too empty
        (``min_occ`` / ``min_cols``).

    Overlaps are overwritten by the later window in raster order. The rest of
    the world noise stays fixed (reproducible given ``seed`` + try index).
    """
    scope = str(screen.get("scope", "anchors")).lower()
    if scope not in ("anchors", "all"):
        raise ValueError(f"noise_screen.scope must be anchors|all, got {scope!r}")
    if scope == "anchors" and (
        not one_hot_at_anchors or not anchor_ids or not anchor_grid_positions
    ):
        return z
    if not anchor_ids or not anchor_grid_positions:
        return z
    max_tries = int(screen.get("max_tries", 8))
    max_thick = float(screen.get("max_thick_frac", 0.15))
    screen_steps = int(screen.get("screen_steps", 12))
    thick_thresh = float(screen.get("thick_thresh", 24.0))
    min_occ = int(screen.get("min_occ", 0 if scope == "anchors" else 400))
    min_cols = int(screen.get("min_cols", 0 if scope == "anchors" else 64))
    if max_tries < 1:
        return z
    vertical_ax = [i for i in range(3) if i not in planar_axes][0]
    device = z.device
    cond = merged_cond["cond"].to(device)
    neg = merged_cond["neg_cond"].to(device)[:1]
    C = z.shape[1]
    ss_reso = int(pipeline.models["sparse_structure_flow_model"].resolution)
    use_ot = window_ot_conds is not None and len(window_ot_conds) == len(windows)

    for wi, win in enumerate(windows):
        aid_idx = anchor_index_for_window(win, anchor_ids, anchor_grid_positions)
        if scope == "anchors" and aid_idx is None:
            continue
        sl = _window_ss_slices(win, scale)
        if use_ot and scope == "all":
            cond_1 = window_ot_conds[wi].to(device)
            label = "ot"
            if aid_idx is not None:
                label = anchor_ids[aid_idx]
        elif aid_idx is not None:
            cond_1 = cond[aid_idx : aid_idx + 1]
            label = anchor_ids[aid_idx]
        else:
            nearest = _nearest_anchor_index(win, anchor_ids, anchor_grid_positions)
            cond_1 = cond[nearest : nearest + 1]
            label = f"near:{anchor_ids[nearest]}"
        best_crop = None
        best_score = float("inf")
        best_thick = float("inf")
        best_n = 0
        chosen = 0
        passed = False
        for try_i in range(max_tries):
            if try_i == 0:
                crop = z[:, :, sl[0], sl[1], sl[2]].contiguous().clone()
            else:
                g = torch.Generator(device="cpu")
                g.manual_seed(int(seed) * 10007 + wi * 97 + try_i)
                crop = torch.randn(
                    1, C, ss_reso, ss_reso, ss_reso, generator=g, device="cpu"
                ).to(device=device, dtype=z.dtype)
            occ = _sample_ss_crop_occ(
                pipeline,
                crop,
                cond_1,
                neg,
                steps=screen_steps,
                cfg_strength=cfg_strength,
                cfg_interval=cfg_interval,
                rescale_t=rescale_t,
            )
            xyz = torch.argwhere(occ)[:, [0, 2, 3, 4]][:, 1:].detach().cpu().numpy()
            thick, n_occ, n_cols = _crop_occ_stats(
                xyz, vertical_ax=vertical_ax, thresh=thick_thresh
            )
            score, ok = screen_crop_score(
                thick, n_occ, n_cols,
                max_thick=max_thick, min_occ=min_occ, min_cols=min_cols,
            )
            if score < best_score:
                best_score = score
                best_thick = thick
                best_n = n_occ
                best_crop = crop
                chosen = try_i
                passed = ok
            if ok:
                break
        assert best_crop is not None
        z[:, :, sl[0], sl[1], sl[2]] = best_crop
        if verbose:
            status = "ok" if passed else "best-effort"
            thick_s = f"{best_thick:.3f}" if best_thick == best_thick else "nan"
            print(
                f"[screen] win{wi} {label} thick={thick_s} n={best_n} "
                f"try={chosen}/{max_tries} ({status})"
            )
    return z


def _nearest_anchor_index(
    win: WindowSpec,
    anchor_ids: Sequence[str],
    anchor_grid_positions: dict[str, tuple[int, int]],
) -> int:
    """Planar-nearest anchor for a window that is not itself an anchor cell."""
    ix, iy, _ = win.grid_index
    best_i, best_d = 0, 1e18
    for i, aid in enumerate(anchor_ids):
        pos = anchor_grid_positions.get(aid)
        if pos is None:
            continue
        ax, ay = int(pos[0]), int(pos[1])
        d = (ix - ax) ** 2 + (iy - ay) ** 2
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


class TopoContextInjector:
    """Fuse per-window CLIP-vision topology tokens into the cross-attn context.

    ``topo_conds[wi]`` is ``[P, D]`` (CLIP vision patch tokens after the
    pretrained ``visual_projection``, so D matches the text-model ctx width).

    - ``concat``: context = [text tokens ; vision tokens], extra tokens carry
      the topology signal; the CFG negative branch is padded with zero tokens.
    - ``add``: a single pooled vision vector is added to every text token; the
      negative branch is unchanged (adding zero).

    No trainable parameters: the only transform is CLIP's own visual_projection.
    """

    def __init__(self, topo_conds, fusion: str = "concat", weight: float = 1.0):
        self.conds = topo_conds
        self.fusion = str(fusion).lower()
        if self.fusion not in ("concat", "add"):
            raise ValueError(f"unknown topo fusion {fusion!r} (concat|add)")
        self.weight = float(weight)

    def _vision(self, wi: int, ref: torch.Tensor) -> torch.Tensor:
        v = self.conds[wi]
        if not torch.is_tensor(v):
            v = torch.as_tensor(v)
        return v.to(device=ref.device, dtype=ref.dtype) * self.weight  # [P,D]

    def context(self, wi: int, base: torch.Tensor) -> torch.Tensor:
        """Positive branch: base [B,T,D] → topology-fused context."""
        v = self._vision(wi, base)
        if self.fusion == "concat":
            vseq = v[None].expand(base.shape[0], -1, -1)  # [B,P,D]
            return torch.cat([base, vseq], dim=1)
        vpool = v.mean(dim=0, keepdim=True)  # [1,D] global semantic vector
        return base + vpool[None]

    def neg_context(self, wi: int, neg: torch.Tensor) -> torch.Tensor:
        """Negative branch: zero topology contribution (proper CFG contrast)."""
        if self.fusion == "concat":
            P = int(self.conds[wi].shape[0])
            pad = torch.zeros(
                neg.shape[0], P, neg.shape[-1], device=neg.device, dtype=neg.dtype
            )
            return torch.cat([neg, pad], dim=1)
        return neg


@torch.no_grad()
def sample_ss_world_multidiffusion(
    pipeline,
    merged_cond: dict,
    windows: Sequence[WindowSpec],
    world_voxel: tuple[int, int, int],
    anchors_planar: Sequence[Sequence[float]],
    sigma_planar: float,
    *,
    steps: int = 25,
    cfg_strength: float = 3.5,
    cfg_interval: tuple[float, float] = (0.5, 1.0),
    rescale_t: float = 3.0,
    voxel_to_world: float = 1.0,
    planar_axes: tuple[int, int] = (0, 1),
    seed: int = 42,
    verbose: bool = True,
    one_hot_at_anchors: bool = False,
    anchor_ids: Sequence[str] | None = None,
    anchor_grid_positions: dict[str, tuple[int, int]] | None = None,
    cond_fusion: str = "blend",
    window_ot_conds: Sequence[torch.Tensor] | None = None,
    window_update: str = "jacobi",
    topo_injector: "TopoContextInjector | None" = None,
    blend_schedule: dict | None = None,
    velocity_conflict: dict | None = None,
    noise_screen: dict | None = None,
    ss_ground_plane: dict | None = None,
    filament_guide: dict | None = None,
    smc: dict | None = None,
    sdedit: dict | None = None,
    ss_vel_dump: dict | None = None,
    ss_noise_audit: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared-world SS sampling with Eq.2 window fusion + Eq.4 / OT cond fusion.

    ``cond_fusion``:
      - ``blend``: per-step K-way velocity weighting (interpolation baseline)
      - ``ot``: scheme A — each window uses a single precomputed ``C_m^{OT}``
      - ``blend_center``: diagnostic velocity blend with constant window weights
      - ``token_linear``: diagnostic single condition, arithmetic token mixture

    ``window_update``:
      - ``jacobi`` (default): every window reads the same ``z``; fused velocity
        is written once per step. This is Eq.2–3 and is x/y symmetric.
      - ``gs_forward``: raster-order Gauss–Seidel, each window immediately
        writes its normalized share into ``z`` for later windows to read.
      - ``gs_symmetric``: forward sweep with Δt/2 then reverse sweep with Δt/2;
        symmetric under window-order reversal, same total step length.

    ``blend_schedule`` (blend only): ``{t_hard, p_max}`` soft→hard weight power.
    ``velocity_conflict`` (blend only): ``{strength, t_start, max_power}``
    reweight per-anchor velocities by disagreement with the spatial consensus.
    ``noise_screen``: ``{max_tries, max_thick_frac, ...}`` resample pure-anchor
    SS crops that decode as thick objects.
    ``ss_ground_plane``: ``{flat_anchor_indices, z_lo, z_hi, ...}`` push
    out-of-band latent toward empty after each Euler step (replaces post-hoc
    ``thin_ground`` for sphere / board-height control).
    ``smc``: twisted Feynman–Kac particle filter (core/smc_twist). ``particles``
    个粒子在 batch 维并行，``resample_fracs``（总步数比例）处由 x̂0 = x_t −
    t·v̂ 的稠密化解码算带内生长覆盖得分，``w ∝ exp(β·(s−max s))``，ESS 低于
    ``ess_frac``·K 时系统重采样；最终保留得分最高粒子。要求
    ``cond_fusion="ot"`` 且 ``window_update="jacobi"``；与 noise_screen /
    filament_guide / topo_injector / ss_ground_plane / blend_schedule 互斥。
    必需键：``planar_weights``（[X,Y] 稠密带软权重，与复合阶段同一场）。

    Returns:
        coords [N,4], voxels occupancy [1,1,X,Y,Z], z_s world latent [1,C,xs,ys,zs]
    """
    flow_model = pipeline.models["sparse_structure_flow_model"]
    decoder = pipeline.models["sparse_structure_decoder"]
    sampler = pipeline.sparse_structure_sampler
    device = pipeline.device
    ss_reso = int(flow_model.resolution)
    scale = _ss_scale(windows[0].size, ss_reso)
    sx, sy, sz = world_voxel
    world_ss = (sx // scale, sy // scale, sz // scale)

    # ── twisted SMC（Feynman–Kac）设置：K 粒子并行 + 中间时刻扭转重采样 ────
    smc_P = 1
    smc_steps: set[int] = set()
    smc_planar_w = None
    smc_beta = 10.0
    smc_ess_frac = 0.5
    smc_score_kw: dict = {}
    smc_lookahead: dict | None = None
    smc_chunk = 0
    if smc is not None:
        if str(cond_fusion).lower() != "ot":
            raise ValueError("smc requires cond_fusion='ot' (single-cond windows)")
        if str(window_update).lower() != "jacobi":
            raise ValueError("smc requires window_update='jacobi' (needs world velocity for x0)")
        for _k, _v in (
            ("noise_screen", noise_screen),
            ("topo_injector", topo_injector),
            ("ss_ground_plane", ss_ground_plane),
            ("blend_schedule", blend_schedule),
        ):
            if _v is not None:
                raise ValueError(f"smc is incompatible with {_k}")
        if filament_guide is not None and str(filament_guide.get("mode", "mix")) != "mix":
            raise ValueError("smc + filament_guide requires mode='mix'")
        smc_P = int(smc.get("particles", 6))
        if smc_P < 1:
            raise ValueError("smc.particles must be >= 1")
        fracs = smc.get("resample_fracs", (0.4, 0.6, 0.8))
        smc_steps = {
            min(max(int(round(float(f) * steps)) - 1, 0), steps - 1) for f in fracs
        }
        smc_planar_w = np.asarray(smc["planar_weights"], dtype=np.float64)
        if smc_planar_w.shape != (sx, sy):
            raise ValueError(
                f"smc.planar_weights shape {smc_planar_w.shape} != {(sx, sy)}"
            )
        smc_beta = float(smc.get("beta", 10.0))
        smc_ess_frac = float(smc.get("ess_frac", 0.5))
        smc_chunk = max(0, int(smc.get("chunk", 8)))
        smc_score_kw = {
            "ground_pct": float(smc.get("ground_pct", 15.0)),
            "smooth_k": int(smc.get("smooth_k", 5)),
            "band_thresh": float(smc.get("band_thresh", 0.5)),
            "min_growth": float(smc.get("min_growth", 4.0)),
            "cont_weight": float(smc.get("cont_weight", 0.0)),
        }
        _la = smc.get("lookahead") or {}
        if _la.get("enabled"):
            smc_lookahead = {
                "divisor": max(1, int(_la.get("step_divisor", 2))),
                "samples": max(1, int(_la.get("samples", 1))),
                "jitter": float(_la.get("jitter", 0.1)),
            }
        if verbose:
            print(
                f"[smc] twisted Feynman–Kac ON: K={smc_P} beta={smc_beta} "
                f"resample at steps {sorted(smc_steps)} ess_frac={smc_ess_frac}"
                + (
                    f" lookahead(div={smc_lookahead['divisor']},"
                    f"M={smc_lookahead['samples']})"
                    if smc_lookahead
                    else " (myopic x0 scores)"
                )
            )

    torch.manual_seed(seed)
    repaint_mask = None
    repaint_eps = None
    if sdedit is not None:
        # SDEdit 式半噪声启动 / RePaint 硬约束基底（mode="repaint"）。
        # z_init = 带形薄板占用经 SS VAE 编码的 latent（几何先验，无梯度）。
        t0 = float(sdedit["t_start"])
        z_init = sdedit["z_init"].to(device=device)
        if z_init.shape[0] != smc_P:
            z_init = z_init.expand(smc_P, -1, -1, -1, -1)
        if str(sdedit.get("mode", "sdedit")).lower() == "repaint":
            from core.topo_compose import repaint_known  # noqa: F401
            t0 = 1.0  # RePaint 从全噪声起步（基底由每步覆盖维持）
            repaint_mask = sdedit["mask"].to(device=device)  # [1,1,Xs,Ys,Zs] bool
            if repaint_mask.shape[0] != 1:
                raise ValueError("sdedit.mask must be [1,1,Xs,Ys,Zs]")
            g = torch.Generator(device="cpu")
            g.manual_seed(int(seed) * 31337 + 7)
            repaint_eps = torch.randn(
                smc_P, z_init.shape[1], *world_ss, generator=g
            ).to(device=device, dtype=z_init.dtype)
            if verbose:
                print(
                    f"[repaint] hard-constraint slab: mask cells="
                    f"{int(repaint_mask.sum())}/{repaint_mask.numel()}"
                )
        if verbose:
            print(f"[sdedit] t_start={t0} (z_init {tuple(z_init.shape)})")
    if smc is not None and bool(smc.get("seed_ladder", False)):
        # 初始总体按 seed 阶梯逐粒子独立抽取（仍是同一高斯先验的 iid 采样，
        # 只是显式错开种子以保证总体多样性——SMC 的初始分布设计）。
        # 注意必须用全局 manual_seed + 设备上 randn，与单粒子路径逐位一致，
        # 否则 CPU generator 会产生不同的噪声实现（种子相同、样本不同）。
        z = torch.empty(smc_P, flow_model.in_channels, *world_ss, device=device)
        for k in range(smc_P):
            torch.manual_seed(int(seed) + k * 7919)
            z[k : k + 1] = torch.randn(
                1, flow_model.in_channels, *world_ss, device=device, dtype=z.dtype
            )
    else:
        z = torch.randn(smc_P, flow_model.in_channels, *world_ss, device=device)
    if sdedit is not None:
        z = (1.0 - t0) * z_init.to(dtype=z.dtype) + t0 * z
    kernel = torch.as_tensor(
        gaussian_window_kernel_3d(ss_reso), device=device, dtype=z.dtype
    )
    K = int(merged_cond["cond"].shape[0])
    cond = merged_cond["cond"].to(device)
    neg = merged_cond["neg_cond"].to(device)[:1]
    use_ot = str(cond_fusion).lower() in ("ot", "token_linear")
    if use_ot:
        if window_ot_conds is None or len(window_ot_conds) != len(windows):
            raise ValueError("cond_fusion=ot requires window_ot_conds for each window")
        ot_conds = [c.to(device) for c in window_ot_conds]

    ax0, ax1 = planar_axes
    t_pairs = _t_schedule(steps, rescale_t=rescale_t)
    if sdedit is not None:
        # 从 t_start 起去噪（rectified flow 初值已在上方混入 z_init）
        t_pairs = [(t, tp) for (t, tp) in t_pairs if t <= t0 + 1e-9]
        if not t_pairs:
            raise ValueError(f"sdedit t_start={t0} leaves no schedule steps")
        if verbose:
            print(f"[sdedit] {len(t_pairs)} denoise steps from t={t0}")
    params = pipeline.sparse_structure_sampler_params
    cfg_strength = float(cfg_strength if cfg_strength is not None else params.get("cfg_strength", 5.0))
    cfg_interval = tuple(cfg_interval if cfg_interval is not None else params.get("cfg_interval", (0.5, 1.0)))
    dump_steps: set[int] = set()
    dump_grid = None
    dump_dir = None
    if ss_vel_dump:
        dump_dir = str(ss_vel_dump["out_dir"])
        os.makedirs(dump_dir, exist_ok=True)
        dump_grid = tuple(int(x) for x in ss_vel_dump.get("window_grid", (2, 0)))
        targets = [float(x) for x in ss_vel_dump.get("target_t", (1.0, 0.5, 0.15))]
        ts = [p[0] for p in t_pairs]
        used: set[int] = set()
        for tgt in targets:
            cand = [i for i in range(len(ts)) if i not in used]
            best = min(cand, key=lambda i: abs(ts[i] - tgt))
            used.add(best)
            dump_steps.add(best)
        dump_meta = {
            "picked_steps": sorted(dump_steps),
            "picked_t": [ts[i] for i in sorted(dump_steps)],
            "target_t": targets,
            "rescale_t": float(rescale_t),
            "steps": int(steps),
            "window_grid": list(dump_grid),
            "cfg_strength": float(cfg_strength),
            "cfg_interval": [float(cfg_interval[0]), float(cfg_interval[1])],
            "cfg_applied_after": "fuse_anchor_velocities",
            "dump_semantic": "pre_cfg_conditional_anchor_velocities",
        }
        with open(os.path.join(dump_dir, "dump_schedule.json"), "w", encoding="utf-8") as f:
            json.dump(dump_meta, f, indent=2)
        if verbose:
            print(
                f"[ss_vel_dump] steps={dump_meta['picked_steps']} "
                f"t={dump_meta['picked_t']} win={dump_grid}"
            )

    z_before_screen = z.detach().clone() if ss_noise_audit is not None else None
    if noise_screen:
        z = screen_anchor_window_noise(
            pipeline,
            z,
            windows,
            merged_cond,
            one_hot_at_anchors=one_hot_at_anchors,
            anchor_ids=anchor_ids,
            anchor_grid_positions=anchor_grid_positions,
            seed=seed,
            scale=scale,
            cfg_strength=cfg_strength,
            cfg_interval=cfg_interval,
            rescale_t=rescale_t,
            screen=noise_screen,
            planar_axes=planar_axes,
            verbose=verbose,
            window_ot_conds=window_ot_conds if use_ot else None,
        )
    if ss_noise_audit is not None:
        def _noise_sha(tensor: torch.Tensor) -> str:
            return hashlib.sha256(tensor.detach().float().cpu().numpy().tobytes()).hexdigest()

        ss_noise_audit["sha256"] = _noise_sha(z)
        ss_noise_audit["sha256_before_screen"] = _noise_sha(z_before_screen)
        ss_noise_audit["screen_changed"] = (
            ss_noise_audit["sha256"] != ss_noise_audit["sha256_before_screen"]
        )
        ss_noise_audit["shape"] = [int(v) for v in z.shape]
        ss_noise_audit["seed"] = int(seed)
        if verbose:
            print(
                f"[ss] noise sha256={ss_noise_audit['sha256']} "
                f"screen_changed={ss_noise_audit['screen_changed']} shape={tuple(z.shape)}"
            )
        del z_before_screen

    grid = np.stack(
        np.meshgrid(
            np.arange(ss_reso, dtype=np.float64),
            np.arange(ss_reso, dtype=np.float64),
            np.arange(ss_reso, dtype=np.float64),
            indexing="ij",
        ),
        axis=-1,
    )  # [16,16,16,3] in SS indices

    update_mode = str(window_update).lower()
    if update_mode not in ("jacobi", "gs_forward", "gs_symmetric"):
        raise ValueError(f"unknown window_update {window_update!r}")

    apply_schedule = (not use_ot) and bool(blend_schedule)
    if apply_schedule and verbose:
        print(
            f"[strict] blend_schedule SS t_hard={blend_schedule.get('t_hard')} "
            f"p_max={blend_schedule.get('p_max')}"
        )
    apply_conflict = (not use_ot) and bool(velocity_conflict)
    if apply_conflict and verbose:
        print(
            f"[strict] velocity_conflict SS strength={velocity_conflict.get('strength')} "
            f"t_start={velocity_conflict.get('t_start', 1.0)} "
            f"max_power={velocity_conflict.get('max_power', 3.0)}"
        )

    # Precompute per-window SS slices, anchor weight fields and the normalized
    # window-kernel share a_j(x) = W_j(x) / Σ_k W_k(x).  With Σ_j a_j = 1 the
    # Jacobi fused velocity is Σ_j a_j v_j, and a Gauss–Seidel sweep applies
    # the same increment per window immediately so later windows read it.
    wsum = torch.zeros(1, 1, *world_ss, device=device, dtype=z.dtype)
    win_slices: list[tuple[slice, slice, slice]] = []
    win_kw: list[torch.Tensor] = []
    win_aw: list[torch.Tensor | None] = []
    for win in windows:
        sl = _window_ss_slices(win, scale)
        kw = kernel[None, None, ...]
        wsum[:, :, sl[0], sl[1], sl[2]] += kw
        win_slices.append(sl)
        win_kw.append(kw)
        win_aw.append(None)
    win_share: list[torch.Tensor] = []
    for sl, kw in zip(win_slices, win_kw):
        win_share.append(kw / wsum[:, :, sl[0], sl[1], sl[2]].clamp_min(1e-8))

    if not use_ot:
        for wi, win in enumerate(windows):
            # Eq.4: planar weights at world voxel centers covered by this SS crop
            origin = np.asarray(win.origin, dtype=np.float64)
            world_xyz = origin + (grid + 0.5) * float(scale)
            planar = np.stack(
                [
                    world_xyz[..., ax0] * voxel_to_world,
                    world_xyz[..., ax1] * voxel_to_world,
                ],
                axis=-1,
            )
            anchor_idx = None
            if one_hot_at_anchors and anchor_ids and anchor_grid_positions:
                anchor_idx = anchor_index_for_window(win, anchor_ids, anchor_grid_positions)
            if anchor_idx is not None:
                w_np = one_hot_anchor_field(planar.shape[:-1], K, anchor_idx)
            elif cond_fusion == "blend_center":
                w_np = window_center_weight_field(
                    win, planar.shape[:-1], anchors_planar, sigma_planar,
                    voxel_to_world=voxel_to_world, planar_axes=planar_axes,
                )
            else:
                w_np = planar_anchor_weight_field(planar, anchors_planar, sigma=sigma_planar)
            win_aw[wi] = torch.as_tensor(w_np, device=device, dtype=z.dtype)  # [16,16,16,K]

    # Filament L1: per-window soft weights at the same world voxel centers as
    # Eq.4. Same point → same weight in every window (deterministic field).
    win_fw: list[torch.Tensor | None] = [None] * len(windows)
    if filament_guide is not None:
        ffield = filament_guide["field"]
        for wi, win in enumerate(windows):
            origin = np.asarray(win.origin, dtype=np.float64)
            world_xyz = origin + (grid + 0.5) * float(scale)
            planar = np.stack(
                [world_xyz[..., ax0], world_xyz[..., ax1]], axis=-1
            ) * voxel_to_world
            fw_np = ffield.at_points(planar.reshape(-1, planar.shape[-1]))
            win_fw[wi] = torch.as_tensor(
                fw_np.reshape(*planar.shape[:-1], -1), device=device, dtype=z.dtype
            )  # [16,16,16,F]

    # ── L4 late posterior gradient (training-free) ──────────────────────────
    # Planar band fields are precomputed per window at dense resolution; the
    # vertical extent is NOT — every guided step estimates the local ground
    # height from the environment x0 prediction and paves only a thin slab on
    # it (carving what is above). A constant-in-height mask would extrude the
    # band into a full-height wall (v1/v2 lesson). Applied only at t ≤ t_guide.
    win_post: list[dict | None] = [None] * len(windows)
    post_cfg = None
    if filament_guide is not None:
        post_cfg = filament_guide.get("posterior")
    if post_cfg is not None:
        post_gap = int(post_cfg.get("gap", 1))
        post_shoulder = int(post_cfg.get("shoulder", 1))
        dense_n = ss_reso * scale

        def _dilate_planar(m: torch.Tensor, r: int) -> torch.Tensor:
            if r <= 0:
                return m
            k = 2 * r + 1
            return (
                F.max_pool2d(
                    m.to(torch.float32)[None, None],
                    kernel_size=k,
                    stride=1,
                    padding=r,
                )[0, 0]
                > 0.5
            )

        n_post_win = 0
        for wi in range(len(windows)):
            fw = win_fw[wi]
            if fw is None:
                continue
            # win_fw is constant along the local vertical axis; take one slice.
            soft_planar16 = fw.sum(dim=-1).clamp(0.0, 1.0)[:, :, 0]  # [16,16]
            if not bool((soft_planar16 > 1e-6).any()):
                continue
            # 16 → dense planar resolution (nearest), matching the decoder.
            sp_d = soft_planar16.repeat_interleave(scale, dim=0).repeat_interleave(scale, dim=1)
            core = sp_d > float(post_cfg.get("in_thresh", 0.5))
            inner = _dilate_planar(core, post_gap)
            outer = _dilate_planar(core, post_gap + post_shoulder)
            shoulder = outer & (~inner)
            if int(core.sum()) < 8:
                continue
            win_post[wi] = {"soft": sp_d, "core": core, "shoulder": shoulder}
            n_post_win += 1
        if n_post_win:
            post_t_guide = float(post_cfg.get("t_guide", 0.55))
            if verbose:
                print(
                    f"[L4] posterior guidance ON t_guide={post_t_guide} "
                    f"gap={post_gap} shoulder={post_shoulder} windows={n_post_win}"
                )
        else:
            post_cfg = None  # no window intersects a band
            if verbose:
                print("[L4] warning: no window intersects a filament band — guidance idle")

    gp_keep = None
    gp_strength = 1.0
    gp_t_start = 1.0
    if ss_ground_plane:
        flat_idx = list(ss_ground_plane.get("flat_anchor_indices") or [])
        if not flat_idx:
            raise ValueError("ss_ground_plane requires flat_anchor_indices")
        gp_keep = build_ss_ground_plane_mask(
            world_ss,
            anchors_planar,
            sigma_planar,
            flat_anchor_indices=flat_idx,
            min_weight=float(ss_ground_plane.get("min_weight", 0.4)),
            z_lo=int(ss_ground_plane.get("z_lo", 2)),
            z_hi=int(ss_ground_plane.get("z_hi", 6)),
            mode=str(ss_ground_plane.get("mode", "ceiling")),
            scale=scale,
            voxel_to_world=voxel_to_world,
            planar_axes=planar_axes,
            device=device,
            dtype=z.dtype,
        )
        gp_strength = float(ss_ground_plane.get("strength", 1.0))
        gp_t_start = float(ss_ground_plane.get("t_start", 1.0))
        col_constrained = int((~gp_keep[0, 0]).any(dim=-1).sum().item())
        if verbose:
            print(
                f"[ss_ground_plane] mode={ss_ground_plane.get('mode', 'ceiling')} "
                f"flat_idx={flat_idx} z_hi={ss_ground_plane.get('z_hi', 6)} "
                f"cols={col_constrained} strength={gp_strength} t_start={gp_t_start}"
            )

    def window_velocity(z_cur: torch.Tensor, wi: int, t: float, step_idx: int) -> torch.Tensor:
        # K 较大（如 16+）时按 smc_chunk 分批过流模型，显存上限与 K=chunk 相同；
        # 各粒子速度独立，分批数学等价。
        if smc_chunk and z_cur.shape[0] > smc_chunk:
            return torch.cat(
                [
                    window_velocity(z_cur[i : i + smc_chunk], wi, t, step_idx)
                    for i in range(0, z_cur.shape[0], smc_chunk)
                ],
                dim=0,
            )
        sl = win_slices[wi]
        crop = z_cur[:, :, sl[0], sl[1], sl[2]].contiguous()
        if tuple(crop.shape[-3:]) != (ss_reso, ss_reso, ss_reso):
            raise RuntimeError(f"SS crop shape {crop.shape} != {ss_reso}^3")
        if use_ot:
            base_ctx = ot_conds[wi]
            if base_ctx.shape[0] != crop.shape[0]:
                base_ctx = base_ctx.expand(crop.shape[0], -1, -1)
            pos_ctx = topo_injector.context(wi, base_ctx) if topo_injector is not None else base_ctx
            fused = _infer_v(sampler, flow_model, crop, t, pos_ctx, step_idx)
        else:
            aw = win_aw[wi]
            if apply_schedule:
                aw = sharpen_anchor_weights(aw, blend_power_at_t(t, blend_schedule))
            pks = []
            for k in range(K):
                base_k = cond[k : k + 1]
                pos_k = topo_injector.context(wi, base_k) if topo_injector is not None else base_k
                pks.append(_infer_v(sampler, flow_model, crop, t, pos_k, step_idx))
            if (
                dump_dir is not None
                and dump_grid is not None
                and step_idx in dump_steps
                and tuple(windows[wi].grid_index[:2]) == dump_grid
            ):
                power = blend_power_at_t(t, blend_schedule) if apply_schedule else 1.0
                payload = {
                    "step_idx": int(step_idx),
                    "t": float(t),
                    "blend_power": float(power),
                    "window_index": int(wi),
                    "grid_index": list(windows[wi].grid_index),
                    "origin": list(windows[wi].origin),
                    "size": int(windows[wi].size),
                    "ss_scale": int(scale),
                    "ss_slices": [
                        [int(sl[0].start), int(sl[0].stop)],
                        [int(sl[1].start), int(sl[1].stop)],
                        [int(sl[2].start), int(sl[2].stop)],
                    ],
                    "cfg_strength": float(cfg_strength),
                    "cfg_interval": [float(cfg_interval[0]), float(cfg_interval[1])],
                    "cfg_would_apply": bool(
                        cfg_strength > 0 and cfg_interval[0] <= t <= cfg_interval[1]
                    ),
                    "dump_semantic": "pre_cfg_conditional_anchor_velocities",
                }
                torch.save(
                    {
                        "pks": [p.detach().cpu().contiguous() for p in pks],
                        "aw": aw.detach().cpu().contiguous(),
                        "crop": crop.detach().cpu().contiguous(),
                        "meta": payload,
                    },
                    os.path.join(dump_dir, f"frame_step{step_idx:03d}_t{t:.4f}.pt"),
                )
                with open(
                    os.path.join(dump_dir, f"frame_step{step_idx:03d}_meta.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(payload, f, indent=2)
            fused = fuse_anchor_velocities(
                pks, aw, conflict_cfg=velocity_conflict if apply_conflict else None, t=t
            )
        if filament_guide is not None and filament_guide.get("mode", "mix") == "mix":
            fw = win_fw[wi]
            if fw is not None and bool((fw > 0.0).any()):
                wtot = fw.sum(dim=-1)  # [16,16,16]
                active = wtot > 1e-8
                wg = wtot.clamp(max=1.0)  # group strength keeps a valid convex mix
                mixed = fused * (1.0 - wg)[None, None, ...]
                for fi in range(fw.shape[-1]):
                    share = torch.where(active, fw[..., fi] / wtot.clamp_min(1e-8), 0.0)
                    fctx = filament_guide["conds"][fi]
                    if fctx.shape[0] != crop.shape[0]:
                        fctx = fctx.expand(crop.shape[0], -1, -1)
                    fv = _infer_v(sampler, flow_model, crop, t, fctx, step_idx)
                    mixed = mixed + fv * (wg * share)[None, None, ...]
                fused = mixed
        if (
            filament_guide is not None
            and filament_guide.get("mode") == "connection"
            and "conj_conds" in filament_guide
        ):
            # Covariant residual: Φ(env⊕filament) − Φ(env), the minimal change
            # that introduces the filament into the *local* environment; applied
            # along the filament field before CFG.
            fw = win_fw[wi]
            if fw is not None and bool((fw > 0.0).any()):
                gain = float(filament_guide.get("gain", 1.2))
                for fi in range(fw.shape[-1]):
                    a = fw[..., fi].clamp(0.0, 1.0)
                    if not bool((a > 0.0).any()):
                        continue
                    cj = filament_guide["conj_conds"][wi][fi]
                    cj_pred = _infer_v(sampler, flow_model, crop, t, cj, step_idx)
                    direction = cj_pred - fused
                    # Normalize the (small but meaningful) concept direction to
                    # unit RMS; gain then sets its actual velocity magnitude,
                    # like classifier-guidance strength rather than token mass.
                    d_rms = direction.pow(2).mean().sqrt().clamp_min(1e-6)
                    unit = direction / d_rms
                    fused = fused + gain * a[None, None, ...] * unit
        if filament_guide is not None and filament_guide.get("mode") == "joint":
            # "Filament world" velocity uses the SAME anchor weights as the
            # environment: v_fil = Σ_k w_k Φ(C_k^road). The filament is thus
            # parallel-transported through each environment. Convex blend by
            # the filament field keeps soft shoulders.
            fw = win_fw[wi]; awj = win_aw[wi]
            if fw is not None and awj is not None and bool((fw > 0.0).any()):
                for fi in range(fw.shape[-1]):
                    a = fw[..., fi].clamp(0.0, 1.0)
                    if not bool((a > 0.0).any()):
                        continue
                    v_fil = None
                    for k in range(K):
                        rc = filament_guide["joint_conds"][fi][k]
                        pk = _infer_v(sampler, flow_model, crop, t, rc, step_idx)
                        term = pk * awj[..., k][None, None, ...]
                        v_fil = term if v_fil is None else v_fil + term
                    fused = fused * (1.0 - a)[None, None, ...] + v_fil * a[None, None, ...]
        if cfg_strength > 0 and cfg_interval[0] <= t <= cfg_interval[1]:
            neg_ctx = topo_injector.neg_context(wi, neg) if topo_injector is not None else neg
            if neg_ctx.shape[0] != crop.shape[0]:
                neg_ctx = neg_ctx.expand(crop.shape[0], -1, -1)
            neg_pred = _infer_v(sampler, flow_model, crop, t, neg_ctx, step_idx)
            fused = (1.0 + cfg_strength) * fused - cfg_strength * neg_pred
        return fused

    def apply_post_guidance(z_cur: torch.Tensor, t: float, step_idx: int) -> torch.Tensor:
        """L4 spatially-localised, smooth-ground slab guidance per active window.

        1. Per-column ground height from the no-grad environment x0 (low
           percentile → floor), then 2-D smoothed so transition windows do not
           jump; fixed layer is the fallback for empty columns.
        2. Differentiable x0: pave a thin slab on the ground, carve above it in
           the band, ground-level ring outside.
        3. The posterior step is applied ONLY to latent cells inside the
           pave/carve/shoulder region (gradient zeroed elsewhere before RMS
           normalisation), so distant terrain is never degraded (v4 lesson).
        Graphs are built/dropped locally.
        """
        tb = torch.full((1,), 1000 * float(t), device=device)
        Dd = ss_reso * scale
        zz = torch.arange(Dd, device=device)[None, None, :]
        kappa = float(post_cfg.get("kappa", 0.25))
        mix_s = float(post_cfg.get("cond_mix", 1.0))
        lam_carve = float(post_cfg.get("lam_carve", 1.0))
        lam_shoulder = float(post_cfg.get("lam_shoulder", 0.4))
        slab = int(post_cfg.get("slab_thick", 4))
        gpct = float(post_cfg.get("ground_pct", 0.08))
        z_top = int(post_cfg.get("z_top", 40))
        smooth_k = int(post_cfg.get("ground_smooth", 7))
        default_g = int(post_cfg.get("default_ground", 28))
        z_new = z_cur
        for wi, pc in enumerate(win_post):
            if pc is None:
                continue
            sl = win_slices[wi]
            crop0 = z_new[:, :, sl[0], sl[1], sl[2]].detach().contiguous()
            pos_ctx = ot_conds[wi] if use_ot else cond[0:1]

            # Smoothed per-column ground from the no-grad environment x0.
            with torch.no_grad():
                ve0 = flow_model(crop0, tb, pos_ctx, step_idx)
                occ = (torch.sigmoid(decoder(crop0 - t * ve0))[0, 0] > 0.5)
                cum = occ.cumsum(-1)
                total = cum[..., -1:]
                hit = (cum >= (gpct * total).clamp_min(1.0)) & (total > 0)
                ground = hit.float().argmax(-1)
                ground = torch.where(
                    total[..., 0] == 0, torch.full_like(ground, default_g), ground
                ).float()
                if smooth_k > 1:
                    pad = smooth_k // 2
                    ground = F.avg_pool2d(
                        ground[None, None], smooth_k, stride=1, padding=pad
                    )[0, 0]
                ground = ground.round().clamp_min(1).clamp_max(Dd - slab - 2)

            with torch.enable_grad():
                crop = crop0.clone().requires_grad_(True)
                v = flow_model(crop, tb, pos_ctx, step_idx)
                # Road velocity mixed only inside the ground slab layer.
                if mix_s > 0.0 and win_fw[wi] is not None:
                    softp16 = win_fw[wi].sum(dim=-1).clamp(0.0, 1.0)[:, :, 0]
                    ground16 = (ground[::scale, ::scale] // scale).long()
                    zz16 = torch.arange(ss_reso, device=device)[None, None, :]
                    wslab16 = softp16[..., None] * (
                        (zz16 >= ground16[..., None])
                        & (zz16 < ground16[..., None] + max(1, slab // scale))
                    ) * mix_s
                    if bool((wslab16 > 1e-6).any()):
                        for _fi in range(win_fw[wi].shape[-1]):
                            fc = filament_guide["conds"][_fi]
                            if fc is None:
                                continue
                            vf = flow_model(crop, tb, fc, step_idx)
                            v = v * (1.0 - wslab16)[None, None, ...] + vf * wslab16[None, None, ...]
                p = torch.sigmoid(decoder(crop - t * v))[0, 0]  # dense

                g3 = ground.long()[..., None]
                pave_b = pc["soft"][..., None] * ((zz >= g3) & (zz < g3 + slab))
                carve_b = pc["core"][..., None] * ((zz >= g3 + slab) & (zz <= z_top))
                sh_b = pc["shoulder"][..., None] * (
                    (zz >= g3 - 1) & (zz < g3 + slab + 1)
                )

                def _mean(w):
                    return (w * p).sum() / w.sum().clamp_min(1e-8)

                E = -_mean(pave_b.to(p.dtype))
                if bool(carve_b.any()):
                    E = E + lam_carve * _mean(carve_b.to(p.dtype))
                if bool(sh_b.any()):
                    E = E + lam_shoulder * _mean(sh_b.to(p.dtype))
                g = torch.autograd.grad(E, crop)[0]
                # Localise: collapse the dense affected region to latent cells
                # and zero the gradient outside before normalising.
                affected_d = (pave_b > 0) | carve_b | sh_b  # dense bool [Dd,Dd,Dd]
                af = affected_d[None, None].float()
                af = F.max_pool3d(af, kernel_size=scale, stride=scale)[0, 0] > 0.5
                g = g * af[None, None]
                gr = g.pow(2).mean().sqrt().clamp_min(1e-8)
                step = kappa * (g / gr)
            z_new[:, :, sl[0], sl[1], sl[2]] = (
                z_new[:, :, sl[0], sl[1], sl[2]] - step.detach()
            )
        return z_new

    def _smc_resample(z_cur: torch.Tensor, x0_hat: torch.Tensor, step_idx: int) -> torch.Tensor:
        """打分 → 扭转权重 → ESS 不足时系统重采样复制高分粒子。

        得分来源：lookahead 开启时用粗化 rollout 的值函数估计
        V(x_t) ≈ E[s(终局)|x_t]（逼近 Doob h-变换的最优扭转）；否则用
        即时 x̂0 稠密化解码得分（myopic，不保终局排名）。
        """
        from core.smc_twist import (
            dense_band_scores,
            effective_sample_size,
            lookahead_scores,
            smc_weights,
            systematic_resample,
        )

        occ = (decoder(x0_hat) > 0)[:, 0].detach().cpu().numpy()
        imm_scores = dense_band_scores(occ, smc_planar_w, **smc_score_kw)
        if smc_lookahead is not None:
            from core.smc_twist import coarse_schedule

            coarse = coarse_schedule(t_pairs, step_idx + 1, smc_lookahead["divisor"])

            def _roll_step(zr, tt, tt_prev):
                vel = torch.zeros_like(zr)
                for wi in range(len(windows)):
                    sl = win_slices[wi]
                    vel[:, :, sl[0], sl[1], sl[2]] += win_share[wi] * window_velocity(
                        zr, wi, tt, None
                    )
                return zr - (tt - tt_prev) * vel

            def _score(zr):
                occ_r = (decoder(zr) > 0)[:, 0].detach().cpu().numpy()
                return dense_band_scores(occ_r, smc_planar_w, **smc_score_kw)

            scores = lookahead_scores(
                z_cur,
                coarse,
                roll_step=_roll_step,
                score_fn=_score,
                samples=smc_lookahead["samples"],
                jitter=smc_lookahead["jitter"],
                seed=seed * 7919 + step_idx,
            )
        else:
            scores = imm_scores
        w_s = smc_weights(scores, smc_beta)
        ess = effective_sample_size(w_s)
        if verbose:
            msg = ""
            if smc_lookahead is not None:
                msg = f" imm={np.round(imm_scores, 3).tolist()}"
            print(
                f"[smc] step {step_idx} scores={np.round(scores, 3).tolist()}{msg} "
                f"ess={ess:.2f}/{smc_P}"
            )
        if ess < smc_ess_frac * smc_P:
            rng = np.random.default_rng(seed * 100003 + step_idx)
            idx = systematic_resample(w_s, rng=rng)
            if verbose:
                print(f"[smc] step {step_idx} resample idx={idx.tolist()}")
            z_cur = z_cur[torch.as_tensor(idx, device=z_cur.device)]
        return z_cur

    desc = "SS-OT" if use_ot else "SS-MD"
    if update_mode != "jacobi":
        desc += "-GSf" if update_mode == "gs_forward" else "-GSs"
    n_win = len(windows)
    for step_idx, (t, t_prev) in enumerate(tqdm(t_pairs, desc=desc, disable=not verbose)):
        dt = t - t_prev

        def sweep(z_cur: torch.Tensor, order: Sequence[int], dt_use: float) -> torch.Tensor:
            for wi in order:
                sl = win_slices[wi]
                fused = window_velocity(z_cur, wi, t, step_idx)
                z_cur[:, :, sl[0], sl[1], sl[2]] = (
                    z_cur[:, :, sl[0], sl[1], sl[2]] - dt_use * win_share[wi] * fused
                )
            return z_cur

        if update_mode == "jacobi":
            vel = torch.zeros_like(z)
            for wi in range(n_win):
                sl = win_slices[wi]
                vel[:, :, sl[0], sl[1], sl[2]] += win_share[wi] * window_velocity(
                    z, wi, t, step_idx
                )
            smc_now = smc is not None and step_idx in smc_steps
            x0_hat = (z - t * vel) if smc_now else None  # rectified-flow 一步 x̂0
            z = z - dt * vel
            if repaint_mask is not None:
                # RePaint：带区覆盖为基底前向加噪态（t_prev = 步后时刻）
                from core.topo_compose import repaint_known

                z = repaint_known(z, z_init, repaint_eps, repaint_mask, t_prev)
            if smc_now:
                z = _smc_resample(z, x0_hat, step_idx)
        elif update_mode == "gs_forward":
            z = sweep(z, range(n_win), dt)
        else:  # gs_symmetric: forward dt/2 then reverse dt/2
            z = sweep(z, range(n_win), 0.5 * dt)
            z = sweep(z, range(n_win - 1, -1, -1), 0.5 * dt)

        if gp_keep is not None and float(t) <= gp_t_start:
            z = apply_ss_ground_plane(z, gp_keep, strength=gp_strength)

        if post_cfg is not None and float(t) <= post_t_guide:
            z = apply_post_guidance(z, t, step_idx)

    if smc is not None:
        from core.smc_twist import dense_band_scores

        voxels_all = decoder(z) > 0
        occ = voxels_all[:, 0].detach().cpu().numpy()
        scores = dense_band_scores(occ, smc_planar_w, **smc_score_kw)
        best = int(np.argmax(scores))
        if verbose:
            print(
                f"[smc] final scores={np.round(scores, 3).tolist()} "
                f"→ keep particle {best}"
            )
        voxels = voxels_all[best : best + 1]
        z = z[best : best + 1]
    else:
        voxels = decoder(z) > 0
    coords = torch.argwhere(voxels)[:, [0, 2, 3, 4]].int()
    return coords, voxels, z


#: env_bleed 定档值（2026-10-16，demo14-17 对照实验结论）：geo_compose
#: 缺省即开 0.45 全时段渗透——demo16 证明该档位森林段可见调暗泛绿而对象
#: 身份保留；t_lo=0 必须（色调在中低 t 定形，demo14 的 [0.3,1] 窗口无效）。
ENV_BLEED_DEFAULT = {"strength": 0.45, "t_lo": 0.0, "t_hi": 1.0}


def _resolve_env_bleed_cfg(geo: dict) -> dict | None:
    """geo_compose 的 env_bleed 配置解析：键缺省 → 定档默认；显式
    ``null`` 或 ``strength<=0`` → 关闭；显式给值 → 原样保留。"""
    if "env_bleed" not in geo:
        return dict(ENV_BLEED_DEFAULT)
    return geo["env_bleed"]


def _env_bleed_beta(cfg: dict | None, t: float) -> float:
    """env_bleed 时刻表：概念组权重乘以 (1−β)，让本地环境速度保留 β 份额。

    t≥t_hi 时 β=strength（全量渗透：全局色调/光照布局期），t≤t_lo 时 β=0
    （细节期纯概念，保住对象身份），中间线性过渡。cfg 为空或 strength=0
    时恒 0（显式关闭）。只给 strength 时默认全时段 [0,1]——demo14 证明
    高 t 窗口无效，色调在中低 t 定形。
    """
    if not cfg:
        return 0.0
    s = float(cfg.get("strength", 0.0))
    if s <= 0.0:
        return 0.0
    t_lo = float(cfg.get("t_lo", 0.0))
    t_hi = float(cfg.get("t_hi", 1.0))
    if t_hi <= t_lo:
        raise ValueError(f"env_bleed needs t_hi > t_lo, got [{t_lo}, {t_hi}]")
    ramp = min(max((float(t) - t_lo) / (t_hi - t_lo), 0.0), 1.0)
    return s * ramp


def _shell_env_zero_wg(
    wg: torch.Tensor, shell: torch.Tensor | None
) -> torch.Tensor:
    """三向分派：壳层体素的概念混合权重清零（壳层用环境 cond，岸唇=本地地形）。

    ``shell is None`` 或全 False 时逐位不变（assemble/旧路径无此键，行为不变）。
    """
    if shell is None or not bool(shell.any()):
        return wg
    return torch.where(shell, torch.zeros_like(wg), wg)


def _concept_pin_mask(pw: torch.Tensor, pin_thresh: float = 0.5) -> torch.Tensor:
    """oneway Pass B 概念体素掩码：point_weights 最大权重超过阈值。

    默认 0.5（0/1 provenance 与连续带场的历史口径）；provenance 壳层
    （dilate>0，壳层权重 0.5）时调用方传 0.0，让壳层解钉随概念重染。
    """
    return pw.max(dim=1).values > float(pin_thresh)


def _coords_in_window(coords_xyz: torch.Tensor, win: WindowSpec) -> torch.Tensor:
    o = win.origin
    e = win.end
    return (
        (coords_xyz[:, 0] >= o[0])
        & (coords_xyz[:, 0] < e[0])
        & (coords_xyz[:, 1] >= o[1])
        & (coords_xyz[:, 1] < e[1])
        & (coords_xyz[:, 2] >= o[2])
        & (coords_xyz[:, 2] < e[2])
    )


def _local_kernel_at_points(
    local_xyz: torch.Tensor,
    size: int,
    kernel: torch.Tensor,
) -> torch.Tensor:
    """Sample discrete 3D Gaussian kernel at integer local voxel coords."""
    # local_xyz int in [0, size)
    xyz = local_xyz.long().clamp(0, size - 1)
    return kernel[xyz[:, 0], xyz[:, 1], xyz[:, 2]]


@torch.no_grad()
def sample_slat_world_multidiffusion(
    pipeline,
    merged_cond: dict,
    coords: torch.Tensor,
    windows: Sequence[WindowSpec],
    anchors_planar: Sequence[Sequence[float]],
    sigma_planar: float,
    *,
    steps: int = 25,
    cfg_strength: float = 3.5,
    cfg_interval: tuple[float, float] = (0.5, 1.0),
    rescale_t: float = 3.0,
    voxel_to_world: float = 1.0,
    planar_axes: tuple[int, int] = (0, 1),
    seed: int = 42,
    verbose: bool = True,
    one_hot_at_anchors: bool = False,
    anchor_ids: Sequence[str] | None = None,
    anchor_grid_positions: dict[str, tuple[int, int]] | None = None,
    cond_fusion: str = "blend",
    window_ot_conds: Sequence[torch.Tensor] | None = None,
    window_update: str = "jacobi",
    topo_injector: "TopoContextInjector | None" = None,
    blend_schedule: dict | None = None,
    velocity_conflict: dict | None = None,
    slat_pin_windows: Sequence[dict] | None = None,
    filament_guide: dict | None = None,
    neg_cond_override: torch.Tensor | None = None,
    neg_override_scope: str = "all",
    slat_pin: dict | None = None,
    coord_noise: bool = False,
    world_voxel: tuple[int, int, int] | None = None,
    noise_audit: dict | None = None,
):
    """Shared-world SLAT sampling with Eq.2 + Eq.4 / OT cond fusion.

    ``window_update`` selects Jacobi (default, x/y symmetric) or a
    Gauss–Seidel raster sweep (``gs_forward`` / ``gs_symmetric``); see
    :func:`sample_ss_world_multidiffusion` for the semantics.
    ``blend_schedule``: same soft→hard power schedule as SS (blend only).
    ``slat_pin_windows``: ``[{pos:[ix,iy], anchor:id}, ...]`` windows that use
    a single anchor cond instead of the blend/OT mix (white-hole boards).
    ``neg_override_scope``: when ``neg_cond_override`` is set:
      - ``"all"``: every window
      - ``"blend"``: non-one-hot / non-pin windows only
      - ``"mid"``: interior board windows (grid ix,iy both away from border)
    """
    import trellis.modules.sparse as sp

    flow_model = pipeline.models["slat_flow_model"]
    sampler = pipeline.slat_sampler
    device = pipeline.device
    size = windows[0].size

    field_hash = None
    if coord_noise:
        from core.anchorworld.stage_cond import coord_indexed_noise

        if world_voxel is None:
            raise ValueError("slat coord_noise requires world_voxel")
        feats, field_hash = coord_indexed_noise(
            coords,
            int(flow_model.in_channels),
            world_voxel,
            seed,
            device=device,
        )
        if verbose:
            print(
                f"[slat] coord_noise seed={int(seed)} world={tuple(int(v) for v in world_voxel)} "
                f"field_sha256={field_hash} N={coords.shape[0]}"
            )
        noise = sp.SparseTensor(feats=feats, coords=coords)
    else:
        torch.manual_seed(seed)
        noise = sp.SparseTensor(
            feats=torch.randn(coords.shape[0], flow_model.in_channels, device=device),
            coords=coords,
        )
    if noise_audit is not None:
        init = noise.feats.detach()
        noise_audit.clear()
        noise_audit.update({
            "mode": "coord" if coord_noise else "row",
            "seed": int(seed),
            "N": int(coords.shape[0]),
            "channels": int(init.shape[1]),
            "world_voxel": None if world_voxel is None else [int(v) for v in world_voxel],
            "field_sha256": field_hash,
            "gathered_sha256": hashlib.sha256(init.float().cpu().numpy().tobytes()).hexdigest(),
            "coords_sha256": hashlib.sha256(coords.detach().cpu().numpy().tobytes()).hexdigest(),
            "init_feats": init.float().cpu(),
            "init_coords": coords.detach().cpu(),
        })
    sample = noise
    kernel = torch.as_tensor(
        gaussian_window_kernel_3d(size), device=device, dtype=torch.float32
    )

    K = int(merged_cond["cond"].shape[0])
    cond = merged_cond["cond"].to(device)
    neg_null = merged_cond["neg_cond"].to(device)[:1]
    neg_scope = str(neg_override_scope or "all").lower()
    if neg_scope not in ("all", "blend", "mid"):
        raise ValueError(f"unknown neg_override_scope {neg_override_scope!r}")
    # For scope=mid: exclude border grid indices (assumes square 0..G-1 grid).
    _gix = [int(w.grid_index[0]) for w in windows]
    _giy = [int(w.grid_index[1]) for w in windows]
    _gmax_x = max(_gix) if _gix else 0
    _gmax_y = max(_giy) if _giy else 0
    if neg_cond_override is not None:
        neg_ov = neg_cond_override.to(device=device)
        if neg_ov.ndim == 2:
            neg_ov = neg_ov[None]
        neg_ov = neg_ov[:1]
        if verbose:
            print(
                f"[slat] neg_cond_override shape={tuple(neg_ov.shape)} "
                f"scope={neg_scope}"
            )
    else:
        neg_ov = None
    use_ot = str(cond_fusion).lower() in ("ot", "token_linear")
    if use_ot:
        if window_ot_conds is None or len(window_ot_conds) != len(windows):
            raise ValueError("cond_fusion=ot requires window_ot_conds for each window")
        ot_conds = [c.to(device) for c in window_ot_conds]

    # ── SLAT short-range posterior reconstruction (two-stage, v6) ───────────
    # Geometry and the ground are already known (clean coords reused); this only
    # re-generates the filament *appearance* late in SLAT. ``energy`` pulls the
    # on-band one-step x0 prediction toward the model's own road x0 prediction
    # on the SAME coords, weighted by the continuous FilamentField (no hard
    # carve / no hard convex mix), so the edge is reconciled by the model.

    # 单向外观融合（oneway）：Pass B 重采样时，env 体素每步钉扎为 Pass A
    # 干净特征在当前噪声水平的重噪声版（repaint_known 同思路）——概念体素
    # 在注意力里看到环境上下文而调和，env 体素终局与 Pass A 逐位一致。
    pin_mask = None
    pin_ref = None
    pin_eps = None
    if slat_pin is not None:
        ref = slat_pin["ref_feats"].to(device=device, dtype=sample.feats.dtype)
        if ref.shape[0] != sample.feats.shape[0]:
            raise ValueError(
                f"slat_pin ref_feats N={ref.shape[0]} != coords N={sample.feats.shape[0]}"
            )
        # Pass A 输出是反规范化后的；钉扎发生在规范化空间 → 重新归一化
        std0 = torch.tensor(pipeline.slat_normalization["std"], device=device)[None]
        mean0 = torch.tensor(pipeline.slat_normalization["mean"], device=device)[None]
        pin_ref = (ref - mean0) / std0
        pin_mask = slat_pin["mask"].to(device=device, dtype=torch.bool)  # True=钉扎
        if pin_mask.shape[0] != sample.feats.shape[0]:
            raise ValueError("slat_pin mask length mismatch")
        pin_eps = sample.feats.detach().clone()  # Pass B 初始噪声（固定）
        if verbose:
            print(
                f"[slat] oneway pin: {int(pin_mask.sum())}/{pin_mask.shape[0]} "
                f"env voxels pinned to Pass A"
            )

    t_pairs = _t_schedule(steps, rescale_t=rescale_t)
    params = pipeline.slat_sampler_params
    cfg_strength = float(cfg_strength if cfg_strength is not None else params.get("cfg_strength", 5.0))
    cfg_interval = tuple(cfg_interval if cfg_interval is not None else params.get("cfg_interval", (0.5, 1.0)))

    update_mode = str(window_update).lower()
    if update_mode not in ("jacobi", "gs_forward", "gs_symmetric"):
        raise ValueError(f"unknown window_update {window_update!r}")

    apply_schedule = (not use_ot) and bool(blend_schedule)
    if apply_schedule and verbose:
        print(
            f"[strict] blend_schedule SLAT t_hard={blend_schedule.get('t_hard')} "
            f"p_max={blend_schedule.get('p_max')}"
        )
    apply_conflict = (not use_ot) and bool(velocity_conflict)
    if apply_conflict and verbose:
        print(
            f"[strict] velocity_conflict SLAT strength={velocity_conflict.get('strength')} "
            f"t_start={velocity_conflict.get('t_start', 1.0)} "
            f"max_power={velocity_conflict.get('max_power', 3.0)}"
        )

    pin_anchor: dict[tuple[int, int], int] = {}
    if slat_pin_windows:
        if not anchor_ids:
            raise ValueError("slat_pin_windows requires anchor_ids")
        id_list = list(anchor_ids)
        for item in slat_pin_windows:
            pos = item["pos"]
            name = str(item["anchor"])
            if name not in id_list:
                raise ValueError(f"slat_pin anchor {name!r} not in {id_list}")
            pin_anchor[(int(pos[0]), int(pos[1]))] = id_list.index(name)
        if verbose:
            print(
                "[slat_pin] "
                + ", ".join(f"({ix},{iy})→{id_list[k]}" for (ix, iy), k in pin_anchor.items())
            )

    # Precompute per-window voxel membership, local coords, anchor weights and
    # normalized kernel shares a_j(x_i); see the SS sampler for the same setup.
    n_pts = sample.feats.shape[0]
    wsum = torch.zeros(n_pts, device=device, dtype=sample.feats.dtype)
    win_idx: list[torch.Tensor | None] = []
    win_local_coords: list[torch.Tensor | None] = []
    win_kw: list[torch.Tensor | None] = []
    win_aw: list[torch.Tensor | None] = []
    win_force: list[torch.Tensor | None] = []
    win_fw: list[torch.Tensor | None] = []
    # 三向分派壳层掩码（oneway 下凹型）：True = 壳层体素，概念权重清零。
    win_shell: list[torch.Tensor | None] = []
    # Per-window CFG negative: True → use neg_ov; False → TRELLIS null.
    win_use_neg_ov: list[bool] = []
    n_neg_blend = 0
    for wi, win in enumerate(windows):
        forced_k = pin_anchor.get((int(win.grid_index[0]), int(win.grid_index[1])))
        win_force.append(cond[forced_k : forced_k + 1] if forced_k is not None else None)
        mask = _coords_in_window(coords[:, 1:], win)
        if not bool(mask.any()):
            win_idx.append(None)
            win_local_coords.append(None)
            win_kw.append(None)
            win_aw.append(None)
            win_fw.append(None)
            win_shell.append(None)
            win_use_neg_ov.append(False)
            continue
        idx = mask.nonzero(as_tuple=False).flatten()
        local_xyz = coords[idx, 1:] - torch.tensor(win.origin, device=device, dtype=coords.dtype)
        local_coords = torch.cat(
            [torch.zeros((idx.numel(), 1), device=device, dtype=coords.dtype), local_xyz],
            dim=1,
        )
        kw = _local_kernel_at_points(local_xyz.float(), size, kernel).to(sample.feats.dtype)
        wsum[idx] += kw
        win_idx.append(idx)
        win_local_coords.append(local_coords.int())
        win_kw.append(kw)
        is_pure = forced_k is not None
        if use_ot:
            win_aw.append(None)
            # OT windows are single-cond; treat corners via one_hot if requested.
            if one_hot_at_anchors and anchor_ids and anchor_grid_positions:
                is_pure = is_pure or (
                    anchor_index_for_window(win, anchor_ids, anchor_grid_positions) is not None
                )
        else:
            planar = voxel_planar_coords(
                local_xyz.float().cpu().numpy()
                + np.asarray(win.origin, dtype=np.float64)[None, :],
                voxel_to_world=voxel_to_world,
                planar_axes=planar_axes,
            )
            anchor_idx = None
            if one_hot_at_anchors and anchor_ids and anchor_grid_positions:
                anchor_idx = anchor_index_for_window(win, anchor_ids, anchor_grid_positions)
            if anchor_idx is not None:
                is_pure = True
                w_np = one_hot_anchor_field((planar.shape[0],), K, anchor_idx)
            elif cond_fusion == "blend_center":
                w_np = window_center_weight_field(
                    win, (planar.shape[0],), anchors_planar, sigma_planar,
                    voxel_to_world=voxel_to_world, planar_axes=planar_axes,
                )
            else:
                w_np = planar_anchor_weight_field(planar, anchors_planar, sigma=sigma_planar)
            win_aw.append(torch.as_tensor(w_np, device=device, dtype=sample.feats.dtype))
        gix, giy = int(win.grid_index[0]), int(win.grid_index[1])
        is_mid = (0 < gix < _gmax_x) and (0 < giy < _gmax_y)
        if neg_ov is None:
            use_ov = False
        elif neg_scope == "all":
            use_ov = True
        elif neg_scope == "blend":
            use_ov = not is_pure
        else:  # mid
            use_ov = is_mid
        win_use_neg_ov.append(use_ov)
        if use_ov:
            n_neg_blend += 1
        if filament_guide is not None:
            pw = filament_guide.get("point_weights")
            if pw is not None:
                # v9 provenance：与 coords 逐体素对齐的权重（如 geo_compose 的
                # 供体来源），跳过 field 求值（field 只有平面位置、丢 z）。
                win_fw.append(pw[idx].to(dtype=sample.feats.dtype))
            else:
                ffield = filament_guide["field"]
                fplanar = voxel_planar_coords(
                    local_xyz.float().cpu().numpy()
                    + np.asarray(win.origin, dtype=np.float64)[None, :],
                    voxel_to_world=voxel_to_world,
                    planar_axes=planar_axes,
                )
                win_fw.append(
                    torch.as_tensor(ffield.at_points(fplanar), device=device, dtype=sample.feats.dtype)
                )  # [n,F]
            sm = filament_guide.get("shell_env_mask")
            win_shell.append(sm[idx] if sm is not None else None)
        else:
            win_fw.append(None)
            win_shell.append(None)
    if verbose and neg_ov is not None:
        print(
            f"[slat] neg_override applied to {n_neg_blend}/{sum(i is not None for i in win_idx)} "
            f"active windows (scope={neg_scope})"
        )
    # Positions with no covering window (should not happen): keep zero vel
    dead = wsum < 1e-8
    if bool(dead.any()):
        wsum = wsum.clone()
        wsum[dead] = 1.0
    win_share: list[torch.Tensor | None] = [
        (kw / wsum[idx]) if idx is not None else None
        for kw, idx in zip(win_kw, win_idx)
    ]

    def window_velocity(feats: torch.Tensor, wi: int, t: float, step_idx: int):
        idx = win_idx[wi]
        if idx is None:
            return None, None
        local_x = sp.SparseTensor(feats=feats[idx], coords=win_local_coords[wi])
        if win_force[wi] is not None:
            pos_ctx = (
                topo_injector.context(wi, win_force[wi]) if topo_injector is not None else win_force[wi]
            )
            pred = _infer_v(sampler, flow_model, local_x, t, pos_ctx, step_idx)
            fused = pred.feats
        elif use_ot:
            base_ctx = ot_conds[wi]
            pos_ctx = topo_injector.context(wi, base_ctx) if topo_injector is not None else base_ctx
            pred = _infer_v(sampler, flow_model, local_x, t, pos_ctx, step_idx)
            fused = pred.feats
        else:
            aw = win_aw[wi]
            if apply_schedule:
                aw = sharpen_anchor_weights(aw, blend_power_at_t(t, blend_schedule))
            pks = []
            for k in range(K):
                base_k = cond[k : k + 1]
                pos_k = topo_injector.context(wi, base_k) if topo_injector is not None else base_k
                pk = _infer_v(sampler, flow_model, local_x, t, pos_k, step_idx)
                pks.append(pk.feats)
            fused = fuse_anchor_velocities(
                pks, aw, conflict_cfg=velocity_conflict if apply_conflict else None, t=t
            )
        # L4 posterior appearance: late in SLAT, convex-mix the velocity field
        # toward the filament (road) cond inside the band. Geometry is already
        # a thin paved slab from the SS guidance, so this only supplies gray
        # road appearance (and the mix is local to on-band points).
        if (
            filament_guide is not None
            and filament_guide.get("mode") == "posterior"
        ):
            slat_mix_s = float(
                (filament_guide.get("posterior") or {}).get("slat_mix", 1.0)
            )
            fw = win_fw[wi]
            if slat_mix_s > 0.0 and fw is not None and bool((fw > 0.0).any()):
                w_all = fw.sum(dim=-1).clamp(0.0, 1.0) * slat_mix_s  # [n]
                for fi in range(fw.shape[-1]):
                    fctx = filament_guide["conds"][fi]
                    if fctx is None:
                        continue
                    share = (fw[:, fi].clamp(0.0, 1.0) * slat_mix_s)
                    if not bool((share > 1e-6).any()):
                        continue
                    fv = _infer_v(sampler, flow_model, local_x, t, fctx, step_idx)
                    fused = fused * (1.0 - share)[:, None] + fv.feats * share[:, None]
        if filament_guide is not None and filament_guide.get("mode", "mix") == "mix":
            fw = win_fw[wi]
            if fw is not None and bool((fw > 0.0).any()):
                wtot = fw.sum(dim=-1)  # [n]
                active = wtot > 1e-8
                wg = wtot.clamp(max=1.0)
                sh = win_shell[wi]
                if sh is not None:
                    # 三向分派：壳层体素概念权重清零 → 纯环境 cond（该窗 OT
                    # 条件，与 Pass A 同来源）。岸唇是本地地形；水 cond 的
                    # specular 高光沿壳层继承成白边（demo5 实测无效）。
                    wg = _shell_env_zero_wg(wg, sh)
                # env_bleed：概念组权重乘以 (1−β(t))，本地环境速度（该窗 OT
                # 条件）在概念体素上保留 β 份额——连续物体的外观按区域吸收
                # 周围场景（高 t 渗透色调/光照，低 t 回纯概念保细节）。
                # 凸组合仍归一：env 份额 1−wg(1−β)，概念份额 wg(1−β)。
                beta = _env_bleed_beta(filament_guide.get("env_bleed"), t)
                if beta > 0.0:
                    wg = wg * (1.0 - beta)
                mixed = fused * (1.0 - wg)[:, None]
                for fi in range(fw.shape[-1]):
                    share = torch.where(active, fw[:, fi] / wtot.clamp_min(1e-8), 0.0)
                    if filament_guide.get("use_joint_in_mix"):
                        # slat_cond=joint：by_anchor 语句 cond 按锚点高斯权重
                        # 逐体素混合概念速度（与环境 morph 同一套空间权重）。
                        planar_j = voxel_planar_coords(
                            win_local_coords[wi][:, 1:].float().cpu().numpy()
                            + np.asarray(windows[wi].origin, dtype=np.float64)[None, :],
                            voxel_to_world=voxel_to_world,
                            planar_axes=planar_axes,
                        )
                        awj = torch.as_tensor(
                            planar_anchor_weight_field(
                                planar_j, anchors_planar, sigma=sigma_planar
                            ),
                            device=device,
                            dtype=mixed.dtype,
                        )
                        fv_feats = None
                        for k in range(K):
                            rc = filament_guide["joint_conds"][fi].get(k)
                            if rc is None:
                                continue
                            pk = _infer_v(sampler, flow_model, local_x, t, rc, step_idx)
                            term = pk.feats * awj[:, k : k + 1]
                            fv_feats = term if fv_feats is None else fv_feats + term
                        if fv_feats is None:
                            continue
                        mixed = mixed + fv_feats * (wg * share)[:, None]
                        continue
                    # slat_cond=conj（geo_compose 可选）：概念速度改用「该窗 OT
                    # 环境 token + 概念 token」的拼接 cond——概念预测本身被
                    # 本地环境调制，比速度凸组合（env_bleed）更强的本地化通道。
                    if filament_guide.get("use_conj_in_mix"):
                        fctx = filament_guide["conj_conds"][wi][fi]
                    else:
                        fctx = filament_guide["conds"][fi]
                    if fctx is None:
                        continue
                    fv = _infer_v(sampler, flow_model, local_x, t, fctx, step_idx)
                    mixed = mixed + fv.feats * (wg * share)[:, None]
                fused = mixed
        if (
            filament_guide is not None
            and filament_guide.get("mode") == "connection"
            and "conj_conds" in filament_guide
        ):
            fw = win_fw[wi]
            if fw is not None and bool((fw > 0.0).any()):
                gain = float(filament_guide.get("gain", 1.2))
                for fi in range(fw.shape[-1]):
                    a = fw[:, fi].clamp(0.0, 1.0)
                    if not bool((a > 0.0).any()):
                        continue
                    cj = filament_guide["conj_conds"][wi][fi]
                    cj_pred = _infer_v(sampler, flow_model, local_x, t, cj, step_idx)
                    direction = cj_pred.feats - fused
                    d_rms = direction.pow(2).mean().sqrt().clamp_min(1e-6)
                    fused = fused + gain * a[:, None] * (direction / d_rms)
        if filament_guide is not None and filament_guide.get("mode") == "joint":
            fw = win_fw[wi]; awj = win_aw[wi]
            if fw is not None and awj is not None and bool((fw > 0.0).any()):
                for fi in range(fw.shape[-1]):
                    a = fw[:, fi].clamp(0.0, 1.0)
                    if not bool((a > 0.0).any()):
                        continue
                    v_fil = None
                    for k in range(K):
                        rc = filament_guide["joint_conds"][fi][k]
                        pk = _infer_v(sampler, flow_model, local_x, t, rc, step_idx)
                        term = pk.feats * awj[:, k : k + 1]
                        v_fil = term if v_fil is None else v_fil + term
                    fused = fused * (1.0 - a)[:, None] + v_fil * a[:, None]
        if cfg_strength > 0 and cfg_interval[0] <= t <= cfg_interval[1]:
            neg_use = neg_ov if win_use_neg_ov[wi] else neg_null
            neg_ctx = (
                topo_injector.neg_context(wi, neg_use) if topo_injector is not None else neg_use
            )
            neg_pred = _infer_v(sampler, flow_model, local_x, t, neg_ctx, step_idx)
            fused = (1.0 + cfg_strength) * fused - cfg_strength * neg_pred.feats
        return idx, fused

    desc = "SLAT-OT" if use_ot else "SLAT-MD"
    if update_mode != "jacobi":
        desc += "-GSf" if update_mode == "gs_forward" else "-GSs"
    n_win = len(windows)
    feats = sample.feats
    for step_idx, (t, t_prev) in enumerate(tqdm(t_pairs, desc=desc, disable=not verbose)):
        dt = t - t_prev

        def sweep(feats_cur: torch.Tensor, order: Sequence[int], dt_use: float) -> torch.Tensor:
            for wi in order:
                idx, fused = window_velocity(feats_cur, wi, t, step_idx)
                if idx is None:
                    continue
                feats_cur[idx] = feats_cur[idx] - dt_use * win_share[wi][:, None] * fused
            return feats_cur

        if update_mode == "jacobi":
            vel = torch.zeros_like(feats)
            for wi in range(n_win):
                idx, fused = window_velocity(feats, wi, t, step_idx)
                if idx is None:
                    continue
                vel[idx] += win_share[wi][:, None] * fused
            vel[dead] = 0.0
            feats = feats - dt * vel
            if pin_mask is not None:
                from core.topo_compose import repaint_known

                feats = repaint_known(feats, pin_ref, pin_eps, pin_mask, t_prev)
        elif update_mode == "gs_forward":
            feats = sweep(feats, range(n_win), dt)
        else:  # gs_symmetric
            feats = sweep(feats, range(n_win), 0.5 * dt)
            feats = sweep(feats, range(n_win - 1, -1, -1), 0.5 * dt)

        sample = sample.replace(feats)

    std = torch.tensor(pipeline.slat_normalization["std"], device=device)[None]
    mean = torch.tensor(pipeline.slat_normalization["mean"], device=device)[None]
    sample = sample * std + mean
    return sample


def _voxel_window_ownership(
    coords_xyz: torch.Tensor,
    windows: Sequence[WindowSpec],
    kernel: torch.Tensor,
) -> torch.Tensor:
    """Argmax_j W(x−c_j) among covering windows; -1 if uncovered."""
    n = coords_xyz.shape[0]
    device = coords_xyz.device
    best_w = torch.full((n,), -1.0, device=device)
    owner = torch.full((n,), -1, device=device, dtype=torch.long)
    size = windows[0].size
    for win in windows:
        mask = _coords_in_window(coords_xyz, win)
        if not bool(mask.any()):
            continue
        idx = mask.nonzero(as_tuple=False).flatten()
        local = (coords_xyz[idx] - torch.tensor(win.origin, device=device, dtype=coords_xyz.dtype)).float()
        w = _local_kernel_at_points(local, size, kernel)
        better = w > best_w[idx]
        take = idx[better]
        owner[take] = int(win.index)
        best_w[take] = w[better]
    return owner


@torch.no_grad()
def decode_slat_windows_voronoi(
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
) -> str:
    """Decode each voxel once via argmax_j W(x−c_j) ownership (no double Gaussians)."""
    import trellis.modules.sparse as sp
    from plyfile import PlyData

    from .overlap_blend import _save_ply_vertices

    os.makedirs(out_dir, exist_ok=True)
    size = windows[0].size
    kernel = torch.as_tensor(gaussian_window_kernel_3d(size), device=coords.device)
    owner = _voxel_window_ownership(coords[:, 1:], windows, kernel)
    stride = tile_span * (1.0 - overlap_ratio)
    y_sign = -1.0 if flip_y else 1.0

    parts = []
    for win in windows:
        tag = f"{win.grid_index[0]},{win.grid_index[1]}"
        win_dir = os.path.join(out_dir, f"win_{tag}")
        os.makedirs(win_dir, exist_ok=True)

        idx = (owner == int(win.index)).nonzero(as_tuple=False).flatten()
        meta = {
            "window_index": win.index,
            "grid_index": list(win.grid_index),
            "num_voxels": int(idx.numel()),
            "decode": "voronoi",
        }
        with open(os.path.join(win_dir, "window_info.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if idx.numel() == 0:
            continue

        local_xyz = coords[idx, 1:] - torch.tensor(
            win.origin, device=coords.device, dtype=coords.dtype
        )
        local_coords = torch.cat(
            [
                torch.zeros((idx.numel(), 1), device=coords.device, dtype=coords.dtype),
                local_xyz,
            ],
            dim=1,
        ).int()
        local_slat = sp.SparseTensor(feats=slat.feats[idx], coords=local_coords)
        outputs = pipeline.decode_slat(local_slat, list(formats))
        if "gaussian" not in outputs:
            continue
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        ply_path = os.path.join(win_dir, "mesh.ply")
        g.save_ply(ply_path)

        ply = PlyData.read(ply_path)
        v = np.array(ply["vertex"].data.copy())
        ix, iy, _ = win.grid_index
        tx = float(ix) * stride
        # save_ply maps model y → -PLY z; an iy*stride offset in world model-y
        # therefore shifts PLY z by -iy*stride.
        tz = -float(iy) * stride
        v["x"] = (v["x"] * tile_span) + np.float32(tx)
        v["y"] = v["y"] * tile_span * np.float32(y_sign)
        v["z"] = -(v["z"] * tile_span) + np.float32(tz)
        parts.append(v)
        del g, outputs, local_slat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not parts:
        raise RuntimeError("no gaussians decoded from world SLAT")
    merged = np.concatenate(parts, axis=0)
    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _save_ply_vertices(scene_ply, merged)
    with open(os.path.splitext(scene_ply)[0] + "_meta.json", "w") as f:
        json.dump(
            {
                "mode": "latent_multidiffusion_voronoi_decode",
                "num_windows": len(windows),
                "num_gaussians": int(merged.shape[0]),
                "stride": stride,
                "tile_span": tile_span,
                "flip_y": flip_y,
            },
            f,
            indent=2,
        )
    return scene_ply


@torch.no_grad()
def decode_slat_windows_overlap(
    pipeline,
    slat,
    coords: torch.Tensor,
    windows: Sequence[WindowSpec],
    out_dir: str,
    *,
    tile_span: float = 1.0,
    overlap_ratio: float = 0.5,
    flip_y: bool = True,
    kernel_sigma_local: float = 0.03,
    min_opacity: float = 0.01,
    formats: tuple = ("gaussian",),
    opacity_mode: str = "multiply",
) -> str:
    """Decode full halo windows and cross-fade duplicate output Gaussians.

    ``opacity_mode`` is forwarded to :func:`_crossfade_opacity_logits`;
    ``coverage`` keeps the combined seam coverage equal to the original
    per-window opacity (partition-of-unity weights) instead of darkening it.
    """
    import trellis.modules.sparse as sp
    from plyfile import PlyData

    from .overlap_blend import _save_ply_vertices

    os.makedirs(out_dir, exist_ok=True)
    stride = tile_span * (1.0 - overlap_ratio)
    y_sign = -1.0 if flip_y else 1.0
    # Soft-Voronoi temperature in normalized tile units (planar).  A narrow
    # default keeps the full halo as decoder context but feathers only around
    # the core boundary; broad values make whole-window rectangles visible.
    sv_sigma = float(kernel_sigma_local)
    if sv_sigma <= 0:
        raise ValueError("kernel_sigma_local must be > 0")

    parts = []
    raw_gaussians = 0
    kept_gaussians = 0
    for win in windows:
        tag = f"{win.grid_index[0]},{win.grid_index[1]}"
        win_dir = os.path.join(out_dir, f"win_{tag}")
        os.makedirs(win_dir, exist_ok=True)

        mask = _coords_in_window(coords[:, 1:], win)
        idx = mask.nonzero(as_tuple=False).flatten()
        meta: dict[str, Any] = {
            "window_index": win.index,
            "grid_index": list(win.grid_index),
            "num_voxels": int(idx.numel()),
            "decode": "overlap_opacity",
        }
        with open(os.path.join(win_dir, "window_info.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if idx.numel() == 0:
            continue

        local_xyz = coords[idx, 1:] - torch.tensor(
            win.origin, device=coords.device, dtype=coords.dtype
        )
        local_coords = torch.cat(
            [
                torch.zeros((idx.numel(), 1), device=coords.device, dtype=coords.dtype),
                local_xyz,
            ],
            dim=1,
        ).int()
        local_slat = sp.SparseTensor(feats=slat.feats[idx], coords=local_coords)
        outputs = pipeline.decode_slat(local_slat, list(formats))
        if "gaussian" not in outputs:
            continue
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        ply_path = os.path.join(win_dir, "mesh.ply")
        g.save_ply(ply_path)

        ply = PlyData.read(ply_path)
        v = np.array(ply["vertex"].data.copy())
        ix, iy, _ = win.grid_index
        tx = float(ix) * stride
        # save_ply maps model y → -PLY z; offset by iy*stride in world model-y
        # becomes a -iy*stride shift in PLY z.
        tz = -float(iy) * stride
        # Place in world coordinates first; the soft-Voronoi weight needs world xz.
        v["x"] = (v["x"] * tile_span) + np.float32(tx)
        v["y"] = v["y"] * tile_span * np.float32(y_sign)
        v["z"] = -(v["z"] * tile_span) + np.float32(tz)
        # Soft-Voronoi cross-fade weight (planar): 1 where this window is the
        # closest lattice cell, ~0.5 at the shared boundary, fading only where a
        # neighbor is nearer — so interior and world-border gaussians stay opaque
        # (no edge ghosting) and overlapping neighbors cross-fade across the seam.
        w = _soft_voronoi_planar_weights(
            v["x"],
            v["z"],
            win,
            windows,
            stride=stride,
            tile_span=tile_span,
            temperature=max(sv_sigma, 1e-3),
        )
        # Apply in PROBABILITY space: the decoder stores opacity as a logit with
        # many +inf (saturated) gaussians, for which a logit-space subtract does
        # nothing; multiplying sigmoid(opacity) by the weight fades every gaussian.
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
        meta["min_opacity"] = float(min_opacity)
        with open(os.path.join(win_dir, "window_info.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if v.shape[0] == 0:
            del g, outputs, local_slat
            continue
        parts.append(v)
        del g, outputs, local_slat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not parts:
        raise RuntimeError("no gaussians decoded from world SLAT")
    merged = np.concatenate(parts, axis=0)
    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _save_ply_vertices(scene_ply, merged)
    with open(os.path.splitext(scene_ply)[0] + "_meta.json", "w") as f:
        json.dump(
            {
                "mode": "latent_multidiffusion_overlap_decode",
                "num_windows": len(windows),
                "num_gaussians": int(merged.shape[0]),
                "stride": stride,
                "tile_span": tile_span,
                "flip_y": flip_y,
                "kernel_sigma_local": kernel_sigma_local,
                "min_opacity": min_opacity,
                "opacity_mode": opacity_mode,
                "num_gaussians_raw": raw_gaussians,
                "num_gaussians_pruned": raw_gaussians - kept_gaussians,
            },
            f,
            indent=2,
        )
    return scene_ply


@torch.no_grad()
def decode_slat_windows_core_halo(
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
) -> str:
    """Decode each full core+halo window, then keep only its output-space core.

    The old Voronoi path assigns sparse input voxels before decoding.  Boundary
    voxels therefore lose decoder context and can create gaps.  Here every
    window is decoded with its complete halo; ownership is applied afterwards
    to Gaussian centers in world space, so every output is kept exactly once.
    """
    import trellis.modules.sparse as sp
    from plyfile import PlyData

    from .overlap_blend import _save_ply_vertices

    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError("overlap_ratio must be in [0, 1)")
    os.makedirs(out_dir, exist_ok=True)
    stride = tile_span * (1.0 - overlap_ratio)
    halo_width = 0.5 * (tile_span - stride)
    y_sign = -1.0 if flip_y else 1.0
    parts = []
    raw_gaussians = 0
    kept_gaussians = 0

    for win in windows:
        tag = f"{win.grid_index[0]},{win.grid_index[1]}"
        win_dir = os.path.join(out_dir, f"win_{tag}")
        os.makedirs(win_dir, exist_ok=True)
        mask = _coords_in_window(coords[:, 1:], win)
        idx = mask.nonzero(as_tuple=False).flatten()
        meta: dict[str, Any] = {
            "window_index": win.index,
            "grid_index": list(win.grid_index),
            "num_voxels": int(idx.numel()),
            "decode": "core_halo_output_crop",
            "halo_width": halo_width,
        }
        if idx.numel() == 0:
            with open(os.path.join(win_dir, "window_info.json"), "w") as f:
                json.dump(meta, f, indent=2)
            continue

        local_xyz = coords[idx, 1:] - torch.tensor(
            win.origin, device=coords.device, dtype=coords.dtype
        )
        local_coords = torch.cat(
            [
                torch.zeros((idx.numel(), 1), device=coords.device, dtype=coords.dtype),
                local_xyz,
            ],
            dim=1,
        ).int()
        local_slat = sp.SparseTensor(feats=slat.feats[idx], coords=local_coords)
        outputs = pipeline.decode_slat(local_slat, list(formats))
        if "gaussian" not in outputs:
            with open(os.path.join(win_dir, "window_info.json"), "w") as f:
                json.dump(meta, f, indent=2)
            continue
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        ply_path = os.path.join(win_dir, "mesh.ply")
        g.save_ply(ply_path)

        ply = PlyData.read(ply_path)
        v = np.array(ply["vertex"].data.copy())
        ix, iy, _ = win.grid_index
        v["x"] = (v["x"] * tile_span) + np.float32(float(ix) * stride)
        v["y"] = v["y"] * tile_span * np.float32(y_sign)
        # save_ply maps model y → -PLY z; translate by -iy*stride.
        v["z"] = -(v["z"] * tile_span) - np.float32(float(iy) * stride)
        keep = _hard_voronoi_planar_mask(
            v["x"],
            v["z"],
            win,
            windows,
            stride=stride,
            tile_span=tile_span,
        )
        raw_gaussians += int(v.shape[0])
        v = v[keep]
        kept_gaussians += int(v.shape[0])
        meta["num_gaussians_raw"] = int(keep.shape[0])
        meta["num_gaussians_kept"] = int(keep.sum())
        with open(os.path.join(win_dir, "window_info.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if v.shape[0] > 0:
            parts.append(v)
        del g, outputs, local_slat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not parts:
        raise RuntimeError("no gaussians decoded from world SLAT")
    merged = np.concatenate(parts, axis=0)
    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _save_ply_vertices(scene_ply, merged)
    with open(os.path.splitext(scene_ply)[0] + "_meta.json", "w") as f:
        json.dump(
            {
                "mode": "latent_multidiffusion_core_halo_decode",
                "num_windows": len(windows),
                "num_gaussians": int(merged.shape[0]),
                "num_gaussians_raw": raw_gaussians,
                "num_gaussians_removed_as_halo": raw_gaussians - kept_gaussians,
                "stride": stride,
                "tile_span": tile_span,
                "halo_width": halo_width,
                "flip_y": flip_y,
            },
            f,
            indent=2,
        )
    return scene_ply


def _axis_exclusive_range(
    win: WindowSpec,
    windows: Sequence[WindowSpec],
    *,
    axis: int,
    world_extent: int,
    group_axes: tuple[int, int],
) -> tuple[int, int]:
    """Exclusive half-open ``[lo, hi)`` for ``win`` along one voxel axis.

    Tile semantics (``decode_mode=tile``): partition the axis into full
    ``size``-wide slabs ``[0,64), [64,128), …`` (last slab pads to
    ``world_extent``).  Each slab is owned by the sampling window whose
    ``origin[axis]`` equals the slab start when such a window exists;
    otherwise by the window that covers the slab (e.g. last unaligned
    window for a short remainder).

    Sampling windows on the half-stride lattice that are not slab owners
    return an empty range ``(0, 0)`` and are skipped at decode time.
    """
    ga0, ga1 = group_axes
    key = (win.grid_index[ga0], win.grid_index[ga1])
    group = [w for w in windows if (w.grid_index[ga0], w.grid_index[ga1]) == key]
    group = sorted(group, key=lambda w: (w.origin[axis], w.index))
    if not group:
        raise KeyError(f"window index {win.index} not found in exclusive group")

    size = int(win.size)
    extent = int(world_extent)
    if size <= 0:
        raise ValueError("window size must be > 0")

    # Build size-aligned slabs, then assign each slab to one window.
    owner_lo_hi: dict[int, tuple[int, int]] = {w.index: (0, 0) for w in group}
    t = 0
    while t < extent:
        hi = min(t + size, extent)
        # Prefer exact origin match (true tile window).
        owner = next((w for w in group if int(w.origin[axis]) == t), None)
        if owner is None:
            # Remainder / missing aligned origin: window that covers [t, hi).
            covering = [
                w
                for w in group
                if int(w.origin[axis]) <= t and int(w.end[axis]) >= hi
            ]
            if not covering:
                covering = [
                    w
                    for w in group
                    if int(w.origin[axis]) <= t < int(w.end[axis])
                ]
            if not covering:
                t = hi
                continue
            owner = covering[-1]  # latest origin among covers
        lo0, hi0 = owner_lo_hi[owner.index]
        if lo0 == 0 and hi0 == 0:
            owner_lo_hi[owner.index] = (t, hi)
        else:
            owner_lo_hi[owner.index] = (min(lo0, t), max(hi0, hi))
        t = hi

    if win.index not in owner_lo_hi:
        raise KeyError(f"window index {win.index} not found in exclusive group")
    return owner_lo_hi[win.index]


def exclusive_decode_aabb(
    win: WindowSpec,
    windows: Sequence[WindowSpec],
    world_voxel: tuple[int, int, int] | None = None,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Per-window exclusive AABB for tile decode (no voxel decoded twice).

    Returns ``((x0,x1),(y0,y1),(z0,z1))`` half-open bounds in world voxels.
    Non-owner (half-stride) windows get an empty range on the cut axes.
    """
    if world_voxel is None:
        world_voxel = (
            max(w.end[0] for w in windows),
            max(w.end[1] for w in windows),
            max(w.end[2] for w in windows),
        )
    sx, sy, sz = (int(world_voxel[0]), int(world_voxel[1]), int(world_voxel[2]))
    # group by the two axes orthogonal to the exclusive axis
    x0, x1 = _axis_exclusive_range(win, windows, axis=0, world_extent=sx, group_axes=(1, 2))
    y0, y1 = _axis_exclusive_range(win, windows, axis=1, world_extent=sy, group_axes=(0, 2))
    z0, z1 = _axis_exclusive_range(win, windows, axis=2, world_extent=sz, group_axes=(0, 1))
    return (x0, x1), (y0, y1), (z0, z1)


def _coords_in_aabb(
    coords_xyz: torch.Tensor,
    aabb: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> torch.Tensor:
    (x0, x1), (y0, y1), (z0, z1) = aabb
    return (
        (coords_xyz[:, 0] >= x0)
        & (coords_xyz[:, 0] < x1)
        & (coords_xyz[:, 1] >= y0)
        & (coords_xyz[:, 1] < y1)
        & (coords_xyz[:, 2] >= z0)
        & (coords_xyz[:, 2] < z1)
    )


@torch.no_grad()
def decode_slat_windows_tile(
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
    world_voxel: tuple[int, int, int] | None = None,
) -> str:
    """Per-window SLAT decode with size-aligned exclusive tiles (no duplicates).

    Sampling still uses half-overlap windows; decode partitions the world into
    full ``window_size`` slabs ``[0,64), [64,128), …`` via
    :func:`exclusive_decode_aabb`.  Half-stride windows that are not tile
    owners are skipped.  Owned voxels are remapped into the owner window's
    local ``[0, size)`` frame before ``decode_slat``.
    """
    import trellis.modules.sparse as sp
    from plyfile import PlyData

    from .overlap_blend import _save_ply_vertices

    os.makedirs(out_dir, exist_ok=True)
    stride = tile_span * (1.0 - overlap_ratio)
    y_sign = -1.0 if flip_y else 1.0
    if world_voxel is None:
        world_voxel = (
            max(w.end[0] for w in windows),
            max(w.end[1] for w in windows),
            max(w.end[2] for w in windows),
        )

    parts = []
    for win in windows:
        tag = f"{win.grid_index[0]},{win.grid_index[1]}"
        win_dir = os.path.join(out_dir, f"win_{tag}")
        os.makedirs(win_dir, exist_ok=True)

        aabb = exclusive_decode_aabb(win, windows, world_voxel)
        # Must still lie inside the window bbox (decoder local frame).
        mask = _coords_in_window(coords[:, 1:], win) & _coords_in_aabb(coords[:, 1:], aabb)
        idx = mask.nonzero(as_tuple=False).flatten()
        meta = {
            "window_index": win.index,
            "grid_index": list(win.grid_index),
            "num_voxels": int(idx.numel()),
            "decode": "tile_exclusive",
            "exclusive_aabb": {
                "x": list(aabb[0]),
                "y": list(aabb[1]),
                "z": list(aabb[2]),
            },
        }
        with open(os.path.join(win_dir, "window_info.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if idx.numel() == 0:
            continue

        local_xyz = coords[idx, 1:] - torch.tensor(
            win.origin, device=coords.device, dtype=coords.dtype
        )
        local_coords = torch.cat(
            [
                torch.zeros((idx.numel(), 1), device=coords.device, dtype=coords.dtype),
                local_xyz,
            ],
            dim=1,
        ).int()
        local_slat = sp.SparseTensor(feats=slat.feats[idx], coords=local_coords)
        outputs = pipeline.decode_slat(local_slat, list(formats))
        if "gaussian" not in outputs:
            continue
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        ply_path = os.path.join(win_dir, "mesh.ply")
        g.save_ply(ply_path)

        ply = PlyData.read(ply_path)
        v = np.array(ply["vertex"].data.copy())
        ix, iy, _ = win.grid_index
        tx = float(ix) * stride
        # save_ply maps model y → -PLY z; an iy*stride offset in world model-y
        # therefore shifts PLY z by -iy*stride.
        tz = -float(iy) * stride
        v["x"] = (v["x"] * tile_span) + np.float32(tx)
        v["y"] = v["y"] * tile_span * np.float32(y_sign)
        v["z"] = -(v["z"] * tile_span) + np.float32(tz)
        parts.append(v)
        del g, outputs, local_slat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not parts:
        raise RuntimeError("no gaussians decoded from world SLAT")
    merged = np.concatenate(parts, axis=0)
    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _save_ply_vertices(scene_ply, merged)
    with open(os.path.splitext(scene_ply)[0] + "_meta.json", "w") as f:
        json.dump(
            {
                "mode": "latent_multidiffusion_tile_exclusive_decode",
                "num_windows": len(windows),
                "num_gaussians": int(merged.shape[0]),
                "stride": stride,
                "tile_span": tile_span,
                "flip_y": flip_y,
                "world_voxel": list(world_voxel),
            },
            f,
            indent=2,
        )
    return scene_ply


@torch.no_grad()
def decode_slat_world_global(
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
    world_voxel: tuple[int, int, int] | None = None,
    halo: int = 8,
) -> str:
    """Decode exclusive 64³ tiles with a neighbour halo, local coords in-range.

    Previous halo attempt compared voxel AABB against Gaussian world units
    (`aabb * tile_span`), so only the origin city tile survived — the whole
    scene collapsed to a blue cube.  Keep-mask is now in the same PLY frame
    as placement: `(voxel / size - 0.5) * tile_span`.

    Input voxels are the exclusive tile expanded by ``halo`` on the planar
    axes.  The 64³ decoder frame is shifted so those voxels map to local
    ``[0, size+2*halo)`` (slightly past 64 on the far side is accepted; 8–16
    extra is far closer to training than world coords 192).  Output Gaussians
    are cropped back to the exclusive tile in PLY xz.
    """
    import trellis.modules.sparse as sp
    from plyfile import PlyData

    from .overlap_blend import _save_ply_vertices

    os.makedirs(out_dir, exist_ok=True)
    stride = tile_span * (1.0 - overlap_ratio)
    y_sign = -1.0 if flip_y else 1.0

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

    halo = max(0, int(halo))
    parts = []
    skipped = 0
    decoded_voxels = 0
    for win in windows:
        tag = f"{win.grid_index[0]},{win.grid_index[1]}"
        win_dir = os.path.join(out_dir, f"win_{tag}")
        os.makedirs(win_dir, exist_ok=True)
        size = int(win.size)

        aabb = exclusive_decode_aabb(win, windows, world_voxel)
        if aabb[0][0] == aabb[0][1] or aabb[1][0] == aabb[1][1] or aabb[2][0] == aabb[2][1]:
            skipped += 1
            continue

        # Shift decoder origin so the exclusive tile sits inside a local cube
        # that also contains ``halo`` neighbour voxels on the min side.
        decode_origin = (
            max(0, int(aabb[0][0]) - halo),
            max(0, int(aabb[1][0]) - halo),
            max(0, int(aabb[2][0])),
        )
        local_lim = (
            size + 2 * halo,
            size + 2 * halo,
            size,
        )
        xyz = coords[:, 1:]
        local = xyz - torch.tensor(decode_origin, device=coords.device, dtype=coords.dtype)
        mask = (
            (local[:, 0] >= 0)
            & (local[:, 0] < local_lim[0])
            & (local[:, 1] >= 0)
            & (local[:, 1] < local_lim[1])
            & (local[:, 2] >= 0)
            & (local[:, 2] < local_lim[2])
        )
        idx = mask.nonzero(as_tuple=False).flatten()
        meta = {
            "window_index": win.index,
            "grid_index": list(win.grid_index),
            "num_voxels_input": int(idx.numel()),
            "decode": "global_tile_halo",
            "exclusive_aabb": {
                "x": list(aabb[0]),
                "y": list(aabb[1]),
                "z": list(aabb[2]),
            },
            "decode_origin": list(decode_origin),
            "halo": halo,
        }
        with open(os.path.join(win_dir, "window_info.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if idx.numel() == 0:
            skipped += 1
            continue
        decoded_voxels += int(idx.numel())

        local_coords = torch.cat(
            [
                torch.zeros((idx.numel(), 1), device=coords.device, dtype=coords.dtype),
                local[idx],
            ],
            dim=1,
        ).int()
        local_slat = sp.SparseTensor(feats=slat.feats[idx], coords=local_coords)
        outputs = pipeline.decode_slat(local_slat, list(formats))
        if "gaussian" not in outputs:
            skipped += 1
            continue
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        ply_path = os.path.join(win_dir, "mesh.ply")
        g.save_ply(ply_path)

        ply = PlyData.read(ply_path)
        v = np.array(ply["vertex"].data.copy())
        # Place the decoder cube by its voxel origin, not by sampling grid_index
        # (grid_index is 2x denser than exclusive tiles).
        tx = float(decode_origin[0]) * tile_span / float(size)
        tz = -float(decode_origin[1]) * tile_span / float(size)
        v["x"] = (v["x"] * tile_span) + np.float32(tx)
        v["y"] = v["y"] * tile_span * np.float32(y_sign)
        v["z"] = -(v["z"] * tile_span) + np.float32(tz)

        x_lo = (aabb[0][0] / size - 0.5) * tile_span
        x_hi = (aabb[0][1] / size - 0.5) * tile_span
        z0 = -(aabb[1][0] / size - 0.5) * tile_span
        z1 = -(aabb[1][1] / size - 0.5) * tile_span
        z_lo, z_hi = (min(z0, z1), max(z0, z1))
        keep = (v["x"] >= x_lo) & (v["x"] < x_hi) & (v["z"] >= z_lo) & (v["z"] < z_hi)
        meta["num_gaussians_raw"] = int(v.shape[0])
        meta["num_gaussians_kept"] = int(keep.sum())
        meta["keep_box_xz"] = [float(x_lo), float(x_hi), float(z_lo), float(z_hi)]
        with open(os.path.join(win_dir, "window_info.json"), "w") as f:
            json.dump(meta, f, indent=2)
        v = v[keep]
        if v.shape[0] == 0:
            del g, outputs, local_slat
            continue
        parts.append(v)
        del g, outputs, local_slat
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not parts:
        raise RuntimeError("no gaussians decoded from world SLAT")
    merged = np.concatenate(parts, axis=0)
    scene_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _save_ply_vertices(scene_ply, merged)
    with open(os.path.splitext(scene_ply)[0] + "_meta.json", "w") as f:
        json.dump(
            {
                "mode": "latent_multidiffusion_global_tile_halo_decode",
                "num_windows": len(windows),
                "num_skipped_windows": skipped,
                "num_gaussians": int(merged.shape[0]),
                "num_voxels": decoded_voxels,
                "stride": stride,
                "tile_span": tile_span,
                "flip_y": flip_y,
                "world_voxel": list(world_voxel),
                "halo": halo,
            },
            f,
            indent=2,
        )
    return scene_ply



def run_strict_anchorworld(
    pipeline,
    anchor_caches: dict,
    anchor_ids: list[str],
    anchors_planar: Sequence[Sequence[float]],
    windows: Sequence[WindowSpec],
    world_voxel: tuple[int, int, int],
    out_dir: str,
    *,
    sigma: float,
    morphing_params: dict,
    seed: int,
    voxel_to_world: float = 1.0,
    tile_span: float = 1.0,
    overlap_ratio: float = 0.5,
    flip_y: bool = True,
    prune_threshold: float = 1e-3,
    anchor_grid_positions: dict[str, tuple[int, int]] | None = None,
    reuse_coords: torch.Tensor | None = None,
    reuse_slat: dict | None = None,
    topology_cfg: dict | None = None,
    filaments_cfg: dict | None = None,
    border_pad: int = 0,
) -> str:
    """Full strict AnchorWorld: Eq.2–4 SS + SLAT, Voronoi/tile/… Gaussian decode.

    If ``reuse_coords`` is set (``[N,4]`` int), skip SS sampling and use these
    occupied voxels for SLAT + decode only (e.g. re-decode after fixing tile AABB).
    """
    from core.weight_schedules import normalize_and_prune

    # border_pad：世界平面已外扩 border_pad 体素（windows 覆盖外扩世界）。
    # 运行内部全程在 padded 帧工作——锚点平面坐标/格点位置平移，拓扑场用
    # OffsetField 平移求值；缓存文件与最终场景 ply 一律回 canonical 帧。
    border_pad = int(border_pad)
    pad_phys = float(border_pad) * float(voxel_to_world)
    _stride_v = max(1, int(round(windows[0].size * (1.0 - overlap_ratio))))
    pad_cells = border_pad // _stride_v if border_pad else 0
    real_world = (
        world_voxel[0] - 2 * border_pad,
        world_voxel[1] - 2 * border_pad,
        world_voxel[2],
    )
    if border_pad:
        anchors_planar = [(p[0] + pad_phys, p[1] + pad_phys) for p in anchors_planar]
        if anchor_grid_positions:
            anchor_grid_positions = {
                k: (v[0] + pad_cells, v[1] + pad_cells)
                for k, v in anchor_grid_positions.items()
            }
        print(
            f"[strict] border_pad={border_pad} 体素（{pad_cells} 窗格）："
            f"真实世界 {real_world}，padded {world_voxel}"
        )

    def _canon_coords(cd):
        """padded 帧 coords → canonical（缓存/输出文件用）。

        平移回 canonical 帧并裁掉 margin 环：canonical 缓存只含真实世界
        体素（与无 border_pad 的缓存同口径；最终 PLY 在解码侧同样裁
        margin）。env_coords_cache 复用与 topo_continuity_report 的
        provenance 索引都依赖这个不变量——demo41 环境 SS 全新生成后
        margin 环境体素（canon −32..223）曾直接写进缓存导致索引越界。
        """
        if not border_pad:
            return cd
        out = cd.clone()
        out[:, 1] -= border_pad
        out[:, 2] -= border_pad
        keep = (
            (out[:, 1] >= 0) & (out[:, 1] < int(real_world[0]))
            & (out[:, 2] >= 0) & (out[:, 2] < int(real_world[1]))
        )
        return out[keep]

    # Always keep all anchors for continuous guidance; prune only near-zero averages.
    # Use uniform-to-each as seed to decide active set from a mid-world probe.
    mid = [
        0.5 * (windows[0].center[0] + windows[-1].center[0]) * voxel_to_world,
        0.5 * (windows[0].center[1] + windows[-1].center[1]) * voxel_to_world,
    ]
    from .anchor_weights import anchor_gaussian_weights

    w_mid = anchor_gaussian_weights(mid, anchors_planar, sigma=sigma)
    idx, _ = normalize_and_prune(w_mid.tolist(), threshold=prune_threshold)
    # If pruning drops an anchor that still appears strongly elsewhere, keep all
    # when K is small (typical 2-corner experiments).
    if len(anchor_ids) <= 4:
        idx = list(range(len(anchor_ids)))
    active_ids = [anchor_ids[i] for i in idx]
    active_planar = [anchors_planar[i] for i in idx]

    device = pipeline.device
    cond_dicts = []
    for aid in active_ids:
        c = anchor_caches[aid]["cond"]
        cond_dicts.append(
            {"cond": c["cond"].to(device), "neg_cond": c["neg_cond"].to(device)}
        )
    merged = stack_conds(cond_dicts)

    # v7 dual_blend: SS runs once on env conds; SLAT is then sampled once per
    # world (env + each filament class) on the SAME coords and convex-blended.
    is_dual = (
        filaments_cfg is not None
        and str(filaments_cfg.get("mode", "")).lower() == "dual_blend"
    )
    # v9 geo_compose: env SS + one pure-concept SS per class, geometric column
    # compose (core/topo_compose), then a single SLAT with mix guidance.
    is_geo = (
        filaments_cfg is not None
        and str(filaments_cfg.get("mode", "")).lower() == "geo_compose"
    )
    slat_sigma_planar = sigma
    slat_cfg_interval_ov = None
    slat_cfg_strength_ov = None
    if is_dual or is_geo:
        if filaments_cfg.get("slat_sigma") is not None:
            slat_sigma_planar = float(filaments_cfg["slat_sigma"]) * voxel_to_world
        slat_cfg_interval_ov = filaments_cfg.get("slat_cfg_interval")
        slat_cfg_strength_ov = filaments_cfg.get("slat_cfg_strength")

    ss_steps = int(morphing_params.get("sparse_structure_steps", 25))
    slat_steps = int(morphing_params.get("slat_steps", 25))
    cfg_strength = float(morphing_params.get("cfg_strength", 3.5))
    cfg_interval = tuple(morphing_params.get("cfg_interval", (0.5, 1.0)))
    rescale_t = float(morphing_params.get("rescale_t", 3.0))
    one_hot_at_anchors = bool(morphing_params.get("one_hot_at_anchors", False))
    cond_fusion = str(morphing_params.get("cond_fusion", "blend")).lower()
    from core.anchorworld.stage_cond import resolve_stage_fusion

    stage_plan = resolve_stage_fusion(morphing_params)
    ss_cond_fusion = stage_plan["ss"]
    slat_cond_fusion = stage_plan["slat"]
    if stage_plan["legacy"]:
        if (morphing_params.get("condition_norm_restore", False)
                or "ot_condition_sigma" in morphing_params) and cond_fusion not in ("ot", "token_linear"):
            raise ValueError("condition calibration requires cond_fusion ot or token_linear")
        if cond_fusion in ("blend_center", "token_linear"):
            if filaments_cfg is not None or topology_cfg is not None or morphing_params.get("blend_schedule"):
                raise ValueError("diagnostic fusion modes require a plain world without blend_schedule")
            print(f"[strict] diagnostic cond_fusion={cond_fusion}; fixed window-center weights")
        if morphing_params.get("ot_spatial") is not None:
            if not isinstance(morphing_params["ot_spatial"], dict):
                raise ValueError("ot_spatial must be a dict")
            if cond_fusion != "ot" or filaments_cfg is not None:
                raise ValueError("ot_spatial currently supports plain cond_fusion=ot worlds only")
    else:
        # geo_compose 与 mix 支持阶段融合；topology/dual_blend 仍未验证，保持互斥。
        is_mix = (
            filaments_cfg is not None
            and str(filaments_cfg.get("mode", "mix")).lower() == "mix"
        )
        if topology_cfg is not None or (filaments_cfg is not None and not (is_geo or is_mix)):
            raise ValueError("ss_cond_fusion/slat_cond_fusion supports plain, filaments mix, or geo_compose worlds only")
        if one_hot_at_anchors:
            raise ValueError("stage fusion currently requires one_hot_at_anchors=false")
        if morphing_params.get("blend_schedule") and (
            ss_cond_fusion in ("blend_center", "token_linear")
            or slat_cond_fusion in ("blend_center", "token_linear")
        ):
            raise ValueError("diagnostic fusion modes require a plain world without blend_schedule")
        if morphing_params.get("ot_spatial") is not None:
            if not isinstance(morphing_params["ot_spatial"], dict):
                raise ValueError("ot_spatial must be a dict")
            if ss_cond_fusion != "ot" and slat_cond_fusion != "ot":
                raise ValueError("ot_spatial requires an ot stage")
        if "ot_condition_sigma" in morphing_params and ss_cond_fusion not in ("ot", "token_linear") and slat_cond_fusion not in ("ot", "token_linear"):
            raise ValueError("ot_condition_sigma requires an ot or token_linear stage")
        print(
            f"[strict] stage ss_cond_fusion={ss_cond_fusion} slat_cond_fusion={slat_cond_fusion} "
            f"norm_ss={stage_plan['norm_ss']} norm_slat={stage_plan['norm_slat']}"
        )
        for _stage_name, _stage_fusion in (("ss", ss_cond_fusion), ("slat", slat_cond_fusion)):
            if _stage_fusion in ("blend_center", "token_linear"):
                print(
                    f"[strict] diagnostic {_stage_name}_cond_fusion={_stage_fusion}; "
                    "fixed window-center weights"
                )
    window_update = str(morphing_params.get("window_update", "jacobi")).lower()
    blend_schedule = morphing_params.get("blend_schedule")
    if blend_schedule is not None and not isinstance(blend_schedule, dict):
        raise ValueError("morphing.blend_schedule must be a dict or null")
    noise_screen = morphing_params.get("noise_screen") or morphing_params.get(
        "anchor_noise_screen"
    )
    if noise_screen is not None and not isinstance(noise_screen, dict):
        raise ValueError("morphing.noise_screen must be a dict or null")
    schedule_apply = str((blend_schedule or {}).get("apply_to", "both")).lower()
    if blend_schedule and schedule_apply not in ("ss", "slat", "both"):
        raise ValueError("blend_schedule.apply_to must be ss|slat|both")
    ss_schedule = blend_schedule if blend_schedule and schedule_apply in ("ss", "both") else None
    slat_schedule = blend_schedule if blend_schedule and schedule_apply in ("slat", "both") else None
    velocity_conflict = morphing_params.get("velocity_conflict")
    if velocity_conflict is not None and not isinstance(velocity_conflict, dict):
        raise ValueError("morphing.velocity_conflict must be a dict or null")
    if velocity_conflict:
        strength = float(velocity_conflict.get("strength", 2.0))
        max_power = float(velocity_conflict.get("max_power", 3.0))
        if strength < 0.0:
            raise ValueError("velocity_conflict.strength must be >= 0")
        if max_power < 1.0:
            raise ValueError("velocity_conflict.max_power must be >= 1")
        conflict_apply = str(velocity_conflict.get("apply_to", "both")).lower()
        if conflict_apply not in ("ss", "slat", "both"):
            raise ValueError("velocity_conflict.apply_to must be ss|slat|both")
        if conflict_apply in ("ss", "both") and ss_cond_fusion not in ("blend", "blend_center"):
            raise ValueError("velocity_conflict on SS requires cond fusion blend or blend_center")
        if conflict_apply in ("slat", "both") and slat_cond_fusion not in ("blend", "blend_center"):
            raise ValueError("velocity_conflict on SLAT requires cond fusion blend or blend_center")
        print(
            f"[strict] velocity_conflict apply_to={conflict_apply} "
            f"strength={strength} t_start={velocity_conflict.get('t_start', 1.0)} "
            f"max_power={max_power}"
        )
    else:
        conflict_apply = "both"
    ss_conflict = velocity_conflict if velocity_conflict and conflict_apply in ("ss", "both") else None
    slat_conflict = velocity_conflict if velocity_conflict and conflict_apply in ("slat", "both") else None
    if window_update not in ("jacobi", "gs_forward", "gs_symmetric"):
        raise ValueError(
            f"unknown window_update {window_update!r} (jacobi|gs_forward|gs_symmetric)"
        )
    if window_update != "jacobi":
        print(f"[strict] window_update={window_update} — Gauss–Seidel window sweeps")
    if one_hot_at_anchors:
        print(f"[strict] one_hot_at_anchors=True — anchor windows use 100% pure cond")
    if blend_schedule:
        print(
            f"[strict] blend_schedule apply_to={schedule_apply} "
            f"t_hard={blend_schedule.get('t_hard')} p_max={blend_schedule.get('p_max')}"
        )
    if noise_screen:
        print(
            f"[strict] noise_screen scope={noise_screen.get('scope', 'anchors')} "
            f"max_tries={noise_screen.get('max_tries')} "
            f"max_thick_frac={noise_screen.get('max_thick_frac')} "
            f"min_occ={noise_screen.get('min_occ')} min_cols={noise_screen.get('min_cols')}"
        )
    thin_ground = morphing_params.get("thin_ground")
    if thin_ground is not None and not isinstance(thin_ground, dict):
        raise ValueError("morphing.thin_ground must be a dict or null")
    if thin_ground:
        print(
            f"[strict] thin_ground anchors={thin_ground.get('anchor_ids')} "
            f"max_span={thin_ground.get('max_span')} keep_band={thin_ground.get('keep_band')}"
        )
    ss_ground_plane_cfg = morphing_params.get("ss_ground_plane")
    if ss_ground_plane_cfg is not None and not isinstance(ss_ground_plane_cfg, dict):
        raise ValueError("morphing.ss_ground_plane must be a dict or null")
    ss_gp_runtime = None
    if ss_ground_plane_cfg:
        gp_ids = ss_ground_plane_cfg.get("anchor_ids") or []
        gp_idx = [i for i, aid in enumerate(active_ids) if aid in set(gp_ids)]
        if not gp_idx and gp_ids:
            print(f"[ss_ground_plane] warn: no matching anchor_ids in {active_ids}")
        elif gp_idx:
            ss_gp_runtime = dict(ss_ground_plane_cfg)
            ss_gp_runtime["flat_anchor_indices"] = gp_idx
            print(
                f"[strict] ss_ground_plane anchors={gp_ids} idx={gp_idx} "
                f"mode={ss_ground_plane_cfg.get('mode', 'ceiling')} "
                f"z_hi={ss_ground_plane_cfg.get('z_hi', 6)}"
            )

    def _stage_window_conds(fusion, apply_norm, cache_subdir, spatial_name):
        if fusion not in ("ot", "token_linear"):
            return None
        from core.ot_cond_fusion import precompute_window_ot_conds

        print(f"[strict] cond_fusion={fusion} — precompute one condition per window")
        if morphing_params.get("ot_sequential_init"):
            print(f"[strict] ot sequential_init={morphing_params.get('ot_sequential_init')}")
        ot_kwargs_local = {
            "max_iter": int(morphing_params.get("ot_max_iter", 20)),
            "method": str(morphing_params.get("ot_method", "auto")),
            "sinkhorn_epsilon": float(morphing_params.get("ot_sinkhorn_epsilon", 0.05)),
        }
        condition_sigma_local = (
            float(morphing_params["ot_condition_sigma"]) * voxel_to_world
            if "ot_condition_sigma" in morphing_params else sigma
        )
        if not np.isfinite(condition_sigma_local) or condition_sigma_local <= 0:
            raise ValueError("ot_condition_sigma must be positive and finite")
        spatial = None
        if fusion == "ot" and morphing_params.get("ot_spatial") is not None:
            spatial = {
                **morphing_params["ot_spatial"],
                "diagnostics_path": os.path.join(out_dir, "debug", spatial_name),
            }
        conds = precompute_window_ot_conds(
            merged["cond"],
            windows,
            active_planar,
            condition_sigma_local,
            voxel_to_world=voxel_to_world,
            one_hot_at_anchors=one_hot_at_anchors,
            anchor_ids=active_ids,
            anchor_grid_positions=anchor_grid_positions,
            ot_kwargs=ot_kwargs_local,
            token_linear=(fusion == "token_linear"),
            sequential_init=morphing_params.get("ot_sequential_init") or None,
            spatial=spatial,
        )
        if apply_norm:
            from core.anchorworld.anchor_weights import anchor_gaussian_weights
            from core.condition_norm_restore import restore_condition_norm

            if one_hot_at_anchors or morphing_params.get("ot_sequential_init"):
                raise ValueError(
                    "condition_norm_restore currently requires plain no-onehot nonsequential worlds"
                )
            raw_dir = os.path.join(out_dir, "cache", cache_subdir + "_raw")
            os.makedirs(raw_dir, exist_ok=True)
            for wi, c_ot in enumerate(conds):
                torch.save(c_ot.detach().cpu(), os.path.join(raw_dir, f"win_{wi}.pt"))
            conds = [
                restore_condition_norm(ctx, merged["cond"], anchor_gaussian_weights(
                    [win.center[0] * voxel_to_world, win.center[1] * voxel_to_world],
                    active_planar, sigma=condition_sigma_local))
                for win, ctx in zip(windows, conds)
            ]
            print("[strict] condition_norm_restore: per-token radial RMS calibration")
            print(f"[strict] norm_restore on {cache_subdir}; raw kept in {raw_dir}")
        ot_dir_local = os.path.join(out_dir, "cache", cache_subdir)
        os.makedirs(ot_dir_local, exist_ok=True)
        for wi, c_ot in enumerate(conds):
            torch.save(c_ot.detach().cpu(), os.path.join(ot_dir_local, f"win_{wi}.pt"))
        print(f"[strict] precomputed {fusion} conds for {len(conds)} windows → {ot_dir_local}")
        return conds

    def _stage_pair():
        ss_f = ss_cond_fusion
        sl_f = slat_cond_fusion
        if ss_f == sl_f and stage_plan["norm_ss"] == stage_plan["norm_slat"]:
            if ss_f == "token_linear":
                shared_name = "linear_conds"
            elif ss_f == "ot":
                shared_name = "ot_conds"
            else:
                return None, None
            shared = _stage_window_conds(
                ss_f, stage_plan["norm_ss"], shared_name, "spatial_ot.json"
            )
            return shared, shared

        def _cache_name(stage, fusion):
            if fusion == "token_linear":
                return f"{stage}_linear_conds"
            if fusion == "ot":
                return f"{stage}_ot_conds"
            return None

        ss_name = _cache_name("ss", ss_f)
        sl_name = _cache_name("slat", sl_f)
        ss_list = (
            _stage_window_conds(ss_f, stage_plan["norm_ss"], ss_name, "spatial_ot_ss.json")
            if ss_name else None
        )
        sl_list = (
            _stage_window_conds(sl_f, stage_plan["norm_slat"], sl_name, "spatial_ot_slat.json")
            if sl_name else None
        )
        return ss_list, sl_list

    window_ot_conds = None
    window_ot_conds_slat = None
    if not stage_plan["legacy"]:
        window_ot_conds, window_ot_conds_slat = _stage_pair()
    elif cond_fusion in ("ot", "token_linear"):
        from core.ot_cond_fusion import precompute_window_ot_conds

        print(f"[strict] cond_fusion={cond_fusion} — precompute one condition per window")
        if morphing_params.get("ot_sequential_init"):
            print(f"[strict] ot sequential_init={morphing_params.get('ot_sequential_init')}")
        ot_kwargs = {
            "max_iter": int(morphing_params.get("ot_max_iter", 20)),
            "method": str(morphing_params.get("ot_method", "auto")),
            "sinkhorn_epsilon": float(morphing_params.get("ot_sinkhorn_epsilon", 0.05)),
        }
        condition_sigma = (float(morphing_params["ot_condition_sigma"]) * voxel_to_world
                           if "ot_condition_sigma" in morphing_params else sigma)
        if not np.isfinite(condition_sigma) or condition_sigma <= 0:
            raise ValueError("ot_condition_sigma must be positive and finite")
        if condition_sigma != sigma and (is_dual or is_geo):
            raise ValueError("ot_condition_sigma currently supports plain worlds only")
        window_ot_conds = precompute_window_ot_conds(
            merged["cond"],
            windows,
            active_planar,
            condition_sigma,
            voxel_to_world=voxel_to_world,
            one_hot_at_anchors=one_hot_at_anchors,
            anchor_ids=active_ids,
            anchor_grid_positions=anchor_grid_positions,
            ot_kwargs=ot_kwargs,
            token_linear=(cond_fusion == "token_linear"),
            sequential_init=morphing_params.get("ot_sequential_init") or None,
            spatial=({**morphing_params["ot_spatial"],
                      "diagnostics_path": os.path.join(out_dir, "debug", "spatial_ot.json")}
                     if morphing_params.get("ot_spatial") is not None else None),
        )
        # Opt-in diagnostic: radial calibration after fusion, before sampling.
        if morphing_params.get("condition_norm_restore", False):
            from core.condition_norm_restore import restore_condition_norm
            from core.anchorworld.anchor_weights import anchor_gaussian_weights
            if is_dual or is_geo or one_hot_at_anchors or morphing_params.get("ot_sequential_init"):
                raise ValueError("condition_norm_restore currently requires plain no-onehot nonsequential worlds")
            window_ot_conds = [
                restore_condition_norm(ctx, merged["cond"], anchor_gaussian_weights(
                    [win.center[0] * voxel_to_world, win.center[1] * voxel_to_world],
                    active_planar, sigma=condition_sigma))
                for win, ctx in zip(windows, window_ot_conds)
            ]
            print("[strict] condition_norm_restore: per-token radial RMS calibration")
        # Persist OT conds for debugging / reuse.
        ot_dir = os.path.join(out_dir, "cache", "linear_conds" if cond_fusion == "token_linear" else "ot_conds")
        os.makedirs(ot_dir, exist_ok=True)
        for wi, c_ot in enumerate(window_ot_conds):
            torch.save(c_ot.detach().cpu(), os.path.join(ot_dir, f"win_{wi}.pt"))
        print(f"[strict] precomputed {cond_fusion} conds for {len(window_ot_conds)} windows → {ot_dir}")

    # dual_blend/geo_compose: env SLAT may use a different sigma than SS;
    # precompute its own OT list into a separate dir so the SS-sigma cache is
    # never clobbered. Stage-split runs set window_ot_conds_slat themselves.
    if stage_plan["legacy"]:
        window_ot_conds_slat = window_ot_conds
    if stage_plan["legacy"] and (is_dual or is_geo) and cond_fusion == "ot" and slat_sigma_planar != sigma:
        from core.ot_cond_fusion import precompute_window_ot_conds

        ot_kwargs = {
            "max_iter": int(morphing_params.get("ot_max_iter", 20)),
            "method": str(morphing_params.get("ot_method", "auto")),
            "sinkhorn_epsilon": float(morphing_params.get("ot_sinkhorn_epsilon", 0.05)),
        }
        window_ot_conds_slat = precompute_window_ot_conds(
            merged["cond"],
            windows,
            active_planar,
            slat_sigma_planar,
            voxel_to_world=voxel_to_world,
            one_hot_at_anchors=one_hot_at_anchors,
            anchor_ids=active_ids,
            anchor_grid_positions=anchor_grid_positions,
            ot_kwargs=ot_kwargs,
            sequential_init=morphing_params.get("ot_sequential_init") or None,
        )
        ot_slat_dir = os.path.join(out_dir, "cache", "ot_conds_slat")
        os.makedirs(ot_slat_dir, exist_ok=True)
        for wi, c_ot in enumerate(window_ot_conds_slat):
            torch.save(c_ot.detach().cpu(), os.path.join(ot_slat_dir, f"win_{wi}.pt"))
        print(
            f"[strict] precomputed SLAT OT conds (sigma={slat_sigma_planar:.3f}) "
            f"for {len(window_ot_conds_slat)} windows → {ot_slat_dir}"
        )

    if morphing_params.get("audit_stage_noise") or not stage_plan["legacy"]:
        from core.anchorworld.anchor_weights import anchor_gaussian_weights

        weight_rows = []
        for win in windows:
            weights = anchor_gaussian_weights(
                [win.center[0] * voxel_to_world, win.center[1] * voxel_to_world],
                active_planar,
                sigma=sigma,
            )
            weight_rows.append({
                "grid_index": [int(win.grid_index[0]), int(win.grid_index[1])],
                "weights": [float(v) for v in weights],
            })
        os.makedirs(os.path.join(out_dir, "debug"), exist_ok=True)
        with open(os.path.join(out_dir, "debug", "stage_plan.json"), "w", encoding="utf-8") as f:
            json.dump({
                "ss_cond_fusion": ss_cond_fusion,
                "slat_cond_fusion": slat_cond_fusion,
                "norm_ss": bool(stage_plan["norm_ss"]),
                "norm_slat": bool(stage_plan["norm_slat"]),
                "norm_stage": stage_plan["norm_stage"],
                "legacy": bool(stage_plan["legacy"]),
                "slat_coord_noise": bool(morphing_params.get("slat_coord_noise", False)),
                "sigma_planar": float(sigma),
                "window_center_weights": weight_rows,
            }, f, indent=2)

    topo_injector = None
    if topology_cfg is not None:
        from core.topology_cond import encode_window_topo_conds

        topo_conds = encode_window_topo_conds(
            pipeline,
            windows,
            world_voxel,
            topology_cfg,
            out_dir,
            planar_axes=(0, 1),
            # Map row-down follows voxel planar axis1 (anchor [0,0] at image
            # top-left). Independent of PLY flip_y, which is output-only.
            flip_y=bool(topology_cfg.get("flip_y", False)),
        )
        topo_injector = TopoContextInjector(
            topo_conds,
            fusion=topology_cfg.get("fusion", "concat"),
            weight=float(topology_cfg.get("weight", 1.0)),
        )
        print(
            f"[strict] topology control ON — fusion={topo_injector.fusion} "
            f"weight={topo_injector.weight} map={topology_cfg.get('image')}"
        )

    filament_guide = None
    dual_state = None
    dual_decode = None
    geo_state = None
    if filaments_cfg is not None:
        from core.topo_field import (
            FilamentField,
            build_filament_conds,
            parse_filament_map,
            save_filament_cache,
        )

        extent = (
            max(
                max(w.end[0] for w in windows),
                max(w.end[1] for w in windows),
            )
            * voxel_to_world
        )
        if border_pad:
            # 拓扑图只覆盖真实世界 [pad, pad+real)，extent 用真实尺寸
            extent = max(real_world[0], real_world[1]) * voxel_to_world
        parsed = parse_filament_map(
            filaments_cfg["image"],
            filaments_cfg["classes"],
            feather_frac=float(filaments_cfg.get("feather_frac", 0.012)),
            color_tol=float(filaments_cfg.get("color_tol", 0.25)),
        )
        field = FilamentField(parsed, extent=extent, flip_y=bool(filaments_cfg.get("flip_y", True)))
        fconds = build_filament_conds(pipeline, parsed, device=device)
        save_filament_cache(out_dir, parsed, field, fconds)
        if border_pad:
            from core.topo_field import OffsetField

            field = OffsetField(field, offset=pad_phys, extent=extent)
        fil_mode = str(filaments_cfg.get("mode", "mix"))
        if is_dual:
            # Samplers run with filament_guide=None; class SLATs are sampled
            # independently on the env coords and blended afterwards (v7).
            class_conds = []
            for cls in parsed["classes"]:
                from core.topo_field import build_class_cond_dict

                class_conds.append(build_class_cond_dict(pipeline, cls, device=device))
            dual_state = {
                "parsed": parsed,
                "field": field,
                "extent": extent,
                "class_conds": class_conds,
            }
            print(
                f"[strict] dual_blend ON — {len(class_conds)} class(es) "
                f"{[c['name'] for c in parsed['classes']]} extent={extent:.3f} "
                f"slat_sigma={slat_sigma_planar:.3f}"
            )
        elif is_geo:
            # v9: class conds drive one pure-concept SS world each (geometry);
            # the SLAT-stage mix guide (below) only supplies appearance.
            class_conds = []
            for cls in parsed["classes"]:
                from core.topo_field import build_class_cond_dict

                class_conds.append(build_class_cond_dict(pipeline, cls, device=device))
            geo_state = {
                "parsed": parsed,
                "field": field,
                "extent": extent,
                "class_conds": class_conds,
                "geo": dict(filaments_cfg.get("geo") or {}),
            }
            print(
                f"[strict] geo_compose ON — {len(class_conds)} class(es) "
                f"{[c['name'] for c in parsed['classes']]} extent={extent:.3f} "
                f"geo={geo_state['geo']} slat_sigma={slat_sigma_planar:.3f}"
            )
        if is_dual:
            filament_guide = None
        elif is_geo:
            # SLAT-only appearance mix; SS must run clean (filament_guide_ss).
            filament_guide = {
                "field": field,
                "conds": fconds,
                "mode": "mix",
                "gain": 1.0,
                "posterior": None,
            }
        else:
            filament_guide = {
                "field": field,
                "conds": fconds,
                "mode": fil_mode,
                "gain": float(filaments_cfg.get("gain", 2.0)),
                "posterior": filaments_cfg.get("posterior"),
            }
        if not is_dual and not is_geo:
            if filament_guide["posterior"] is not None and not isinstance(
                filament_guide["posterior"], dict
            ):
                raise ValueError("filaments.posterior must be a dict or null")
        if fil_mode == "connection":
            # Conjunction cond per (window, filament): local-environment tokens
            # concatenated with the filament concept tokens. With OT the local
            # environment is that window's OT cond; the residual then reads
            # "introduce a filament into THIS environment".
            if cond_fusion != "ot":
                raise ValueError("filaments.mode=connection currently expects cond_fusion=ot")
            conj = []
            for wi in range(len(windows)):
                env = window_ot_conds[wi].to(device)  # [1,Te,D]
                per_fi = [torch.cat([env, fc], dim=1) for fc in fconds]  # [1,Te+Tf,D]
                conj.append(per_fi)
            filament_guide["conj_conds"] = conj
        if fil_mode == "joint":
            # Native single-sentence cond per (filament, anchor), e.g. "a road
            # through a city/forest". Full-strength on-manifold predictions; the
            # same spatial weights that morph the environment also morph these,
            # so the filament is parallel-transported along the environment.
            joint = []
            for fi, cls in enumerate(parsed["classes"]):
                by_anchor = cls.get("by_anchor") or {}
                per_anchor = {}
                for ai, aid in enumerate(active_ids):
                    jp = by_anchor.get(aid)
                    if not jp:
                        raise ValueError(
                            f"joint mode needs class {cls['name']!r} by_anchor.{aid} prompt"
                        )
                    per_anchor[ai] = pipeline.get_cond([jp])["cond"].to(device)
                joint.append(per_anchor)
            filament_guide["joint_conds"] = joint
        if is_geo and filament_guide is not None:
            # geo_compose 的 SLAT 外观 cond 来源：global（默认，全局概念
            # cond）或 conj（每窗拼接该窗 OT 环境 token + 概念 token——
            # 周围 tile 的语义直接进入概念预测，本地化比 env_bleed 的
            # 速度凸组合更强；机制同 connection 模式，作用于外观通道）。
            slat_cond = str((geo_state["geo"] or {}).get("slat_cond", "global")).lower()
            if slat_cond == "conj":
                if cond_fusion != "ot":
                    raise ValueError("filaments.geo.slat_cond=conj expects cond_fusion=ot")
                # env_repeat：环境 token 重复次数——提高环境语义在 cross-attention
                # 里的占比（默认 1 = 拼接一次）。
                env_rep = int((geo_state["geo"] or {}).get("slat_cond_env_repeat", 1))
                if env_rep < 1:
                    raise ValueError("slat_cond_env_repeat must be >= 1")
                conj = []
                for wi in range(len(windows)):
                    env = window_ot_conds[wi].to(device)  # [1,Te,D]
                    env = env.repeat(1, env_rep, 1)
                    conj.append(
                        [None if fc is None else torch.cat([env, fc], dim=1) for fc in fconds]
                    )
                filament_guide["conj_conds"] = conj
                filament_guide["use_conj_in_mix"] = True
                print(
                    f"[geo_compose] slat_cond=conj env_repeat={env_rep}：概念 cond "
                    "逐窗拼接 OT 环境 token（周围 tile 语义直接进入 Pass B 概念预测）"
                )
            elif slat_cond == "joint":
                # by_anchor 原生语句 cond（"河穿过城市"/"河穿过森林"），Pass B
                # 概念速度按锚点高斯权重逐体素混合——与贴地 morph 同一套权重，
                # 语义本地化最强的档位。要求类配置 by_anchor.{anchor_id}。
                joint = []
                for fi, cls in enumerate(parsed["classes"]):
                    by_anchor = cls.get("by_anchor") or {}
                    per_anchor = {}
                    for ai, aid in enumerate(active_ids):
                        jp = by_anchor.get(aid)
                        if not jp:
                            raise ValueError(
                                f"slat_cond=joint needs class {cls['name']!r} by_anchor.{aid} prompt"
                            )
                        per_anchor[ai] = pipeline.get_cond([jp])["cond"].to(device)
                    joint.append(per_anchor)
                filament_guide["joint_conds"] = joint
                filament_guide["use_joint_in_mix"] = True
                print(
                    "[geo_compose] slat_cond=joint：概念速度 = Σ_k 锚点权重 × "
                    "by_anchor 语句预测（逐体素本地化）"
                )
            elif slat_cond != "global":
                raise ValueError(f"unknown filaments.geo.slat_cond: {slat_cond}")
        if not is_dual and not is_geo:
            print(
                f"[strict] filaments ON — mode={fil_mode} gain={filament_guide['gain']} "
                f"{len(fconds)} class(es) {[c['name'] for c in parsed['classes']]} extent={extent:.3f}"
            )

    # dual_blend / geo_compose both keep SS free of filament guidance; the
    # geo guide below is SLAT-only (appearance mix on the composed coords).
    filament_guide_ss = None if (is_dual or is_geo) else filament_guide

    # L4 backprop through the dense SS decoder needs the memory held by the
    # unused SLAT models; move them to CPU for SS and bring them back afterwards.
    post_active = filament_guide is not None and filament_guide.get("posterior") is not None
    if post_active:
        for _n in ("slat_flow_model", "slat_decoder_gs", "slat_decoder_rf", "slat_decoder_mesh"):
            if _n in pipeline.models:
                pipeline.models[_n].to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[L4] SLAT models offloaded to CPU; GPU MiB {torch.cuda.memory_allocated()/2**20:.0f}")

    print(
        f"[strict] SS Multidiffusion steps={ss_steps} windows={len(windows)} "
        f"K={len(active_ids)} cond_fusion={ss_cond_fusion}"
    )
    ss_noise_audit = {} if morphing_params.get("audit_stage_noise") else None
    geo_env_cache = None
    if is_geo and reuse_coords is None:
        geo_env_cache = (geo_state["geo"] or {}).get("env_coords_cache")
        if geo_env_cache and not os.path.isabs(geo_env_cache):
            for _cand in (
                geo_env_cache,
                os.path.join(os.path.dirname(__file__), "..", "..", geo_env_cache),
            ):
                if os.path.isfile(_cand):
                    geo_env_cache = os.path.abspath(_cand)
                    break
        if geo_env_cache and not os.path.isfile(geo_env_cache):
            print(f"[geo_compose] warn: env_coords_cache {geo_env_cache} 不存在，重跑环境 SS")
            geo_env_cache = None
    if reuse_coords is not None:
        coords = reuse_coords.to(device=device).int()
        if coords.ndim != 2 or coords.shape[1] < 4:
            raise ValueError(f"reuse_coords shape {tuple(coords.shape)} expected [N,4]")
        if border_pad:
            coords = coords.clone()
            coords[:, 1] += border_pad
            coords[:, 2] += border_pad
        print(f"[strict] reuse SS coords N={coords.shape[0]} (skip SS sampling)")
        if ss_noise_audit is not None:
            ss_noise_audit["skipped"] = True
            with open(os.path.join(out_dir, "debug", "ss_noise.json"), "w", encoding="utf-8") as f:
                json.dump(ss_noise_audit, f, indent=2)
        ss_prune = morphing_params.get("ss_prune_small")
        if ss_prune:
            if not isinstance(ss_prune, dict):
                ss_prune = {}
            coords = prune_small_ss_components(
                coords,
                min_size=int(ss_prune.get("min_size", 50)),
                grid=int(ss_prune.get("grid", 5)),
                stride=float(ss_prune.get("stride", windows[0].size * (1.0 - overlap_ratio))),
                size=float(ss_prune.get("size", windows[0].size)),
                skip_corners=bool(ss_prune.get("skip_corners", True)),
            )
        os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
        torch.save(_canon_coords(coords).detach().cpu(), os.path.join(out_dir, "cache", "world_coords.pt"))
    elif geo_env_cache:
        # v9：复用已跑好的环境 SS coords（复合前的 env 基准），跳过环境 SS。
        coords = torch.load(geo_env_cache, map_location="cpu", weights_only=True)
        coords = coords.to(device=device).int()
        if coords.ndim != 2 or coords.shape[1] < 4:
            raise ValueError(f"env_coords_cache shape {tuple(coords.shape)} expected [N,4]")
        if border_pad:
            coords = coords.clone()
            coords[:, 1] += border_pad
            coords[:, 2] += border_pad
        os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
        torch.save(_canon_coords(coords).detach().cpu(), os.path.join(out_dir, "cache", "world_coords.pt"))
        print(
            f"[geo_compose] env SS coords from cache N={coords.shape[0]} "
            f"← {geo_env_cache} (skip env SS)"
        )
    else:
        coords, voxels, z_s = sample_ss_world_multidiffusion(
            pipeline,
            merged,
            windows,
            world_voxel,
            active_planar,
            sigma,
            steps=ss_steps,
            cfg_strength=cfg_strength,
            cfg_interval=cfg_interval,
            rescale_t=rescale_t,
            voxel_to_world=voxel_to_world,
            seed=seed,
            one_hot_at_anchors=one_hot_at_anchors,
            anchor_ids=active_ids,
            anchor_grid_positions=anchor_grid_positions,
            cond_fusion=ss_cond_fusion,
            window_ot_conds=window_ot_conds,
            window_update=window_update,
            topo_injector=topo_injector,
            blend_schedule=ss_schedule,
            velocity_conflict=ss_conflict,
            noise_screen=noise_screen,
            ss_ground_plane=ss_gp_runtime,
            filament_guide=filament_guide_ss,
            ss_vel_dump=morphing_params.get("ss_vel_dump"),
            ss_noise_audit=ss_noise_audit,
        )
        if ss_noise_audit is not None:
            with open(os.path.join(out_dir, "debug", "ss_noise.json"), "w", encoding="utf-8") as f:
                json.dump(ss_noise_audit, f, indent=2)
        if thin_ground:
            thin_ids = thin_ground.get("anchor_ids") or []
            thin_idx = [i for i, aid in enumerate(active_ids) if aid in set(thin_ids)]
            if not thin_idx and thin_ids:
                print(f"[thin_ground] warn: no matching anchor_ids in {active_ids}")
            elif thin_idx:
                coords = thin_ground_columns(
                    coords,
                    active_planar,
                    sigma,
                    thin_anchor_indices=thin_idx,
                    min_weight=float(thin_ground.get("min_weight", 0.4)),
                    max_span=float(thin_ground.get("max_span", 16.0)),
                    keep_band=int(thin_ground.get("keep_band", 10)),
                    voxel_to_world=voxel_to_world,
                )
        ss_prune = morphing_params.get("ss_prune_small")
        if ss_prune:
            if not isinstance(ss_prune, dict):
                ss_prune = {}
            coords = prune_small_ss_components(
                coords,
                min_size=int(ss_prune.get("min_size", 50)),
                grid=int(ss_prune.get("grid", 5)),
                stride=float(ss_prune.get("stride", windows[0].size * (1.0 - overlap_ratio))),
                size=float(ss_prune.get("size", windows[0].size)),
                skip_corners=bool(ss_prune.get("skip_corners", True)),
            )
        if border_pad:
            # 缓存回 canonical 帧：coords 平移回、z_s 裁掉 margin 环
            _ss = windows[0].size // z_s.shape[-1]  # SS 体素/格
            _p = border_pad // _ss
            torch.save(
                z_s[:, :, _p:-_p, _p:-_p, :].detach().cpu(),
                os.path.join(out_dir, "cache", "world_zs.pt"),
            )
        else:
            torch.save(z_s.detach().cpu(), os.path.join(out_dir, "cache", "world_zs.pt"))
        torch.save(_canon_coords(coords).detach().cpu(), os.path.join(out_dir, "cache", "world_coords.pt"))
        print(f"[strict] SS done: coords={coords.shape[0]} world_ss={tuple(z_s.shape)}")
        if morphing_params.get("ss_stop_after"):
            print("[strict] ss_stop_after: skip SLAT/decode")
            return os.path.join(out_dir, "cache", "world_coords.pt")

        del z_s, voxels
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if is_geo and reuse_coords is None:
        # v9 几何双世界复合：每类一次纯概念 SS（带 cache），逐平面柱按
        # 骨架软权重复合进环境 coords，再覆盖 world_coords.pt。
        from core.topo_compose import (
            band_growth_coverage,
            compose_geometry,
            set_ground_method,
        )
        from core.topo_field import skeleton_distance_weights

        geo = geo_state["geo"]
        geo_ground_pct = float(geo.get("ground_pct", 15.0))
        geo_smooth_k = int(geo.get("smooth_k", 5))
        geo_fill = bool(geo.get("fill", True))
        geo_max_dig = geo.get("max_dig", 4.0)  # 默认 4（推荐常量）
        set_ground_method(geo.get("ground_method", "pct"))  # pct | pmf
        planar_grid = (int(world_voxel[0]), int(world_voxel[1]))
        z_hi = int(world_voxel[2]) - 1

        torch.save(
            _canon_coords(coords).detach().cpu(),
            os.path.join(out_dir, "cache", "world_coords_env.pt"),
        )

        # SLAT provenance：概念条件只作用于真正来自概念供体的体素（逐体素，
        # 柱内下段环境基座与上段概念生长区分），替代地图带场作为混合权重——
        # 消除"带框带穿过窗口 → 概念语义经自注意力渗透同窗口建筑"的蓝染。
        prov_cfg = geo.get("slat_provenance") or {}
        prov_on = bool(prov_cfg.get("enabled", True))  # 默认开（推荐常量）
        prov_cls = (
            np.full((planar_grid[0], planar_grid[1], z_hi + 1), -1, dtype=np.int8)
            if prov_on
            else None
        )

        def _filament_w(cd, fi, cls):
            planar = cd[:, 1:3].detach().double().cpu().numpy() * voxel_to_world - pad_phys
            if float(filaments_cfg.get("half_width", 0.0)) > 0.0:
                w = skeleton_distance_weights(
                    filaments_cfg["image"],
                    cls.get("color", "black"),
                    planar,
                    extent=geo_state["extent"],
                    flip_y=bool(filaments_cfg.get("flip_y", True)),
                    half_width=float(filaments_cfg["half_width"]),
                    shoulder=float(filaments_cfg.get("shoulder", 2.0)),
                    color_tol=float(filaments_cfg.get("color_tol", 0.25)),
                    width_from_ink=bool(filaments_cfg.get("width_from_ink", False)),
                    width_scale=float(filaments_cfg.get("width_scale", 1.0)),
                    min_half_width=float(filaments_cfg.get("min_half_width", 0.0)),
                )
            else:
                w = geo_state["field"].at_points(np.clip(planar, 0.0, geo_state["extent"]))[:, fi]
                w = w ** float(filaments_cfg.get("w_power", 1.0))
            if border_pad:
                # margin（出真实世界）权重必须为 0：带不外溢。
                # 上界开区间：extent 是世界尺寸，最后一个有效体素在
                # extent − 1 体素；planar == extent 已是世界外第一柱
                # （demo40 闭区间放行导致出图口 18 根越界概念柱）。
                inside = ((planar >= 0.0) & (planar < geo_state["extent"])).all(axis=1)
                w = np.where(inside, w, 0.0)
            return w

        # RePaint 供体基底（compose_donors.repaint={thick:8}）：带形薄板占用
        # 经 SS VAE 编码 + latent 掩码，供体采样每步硬覆盖带区（v9 已验证：
        # 带内覆盖 100%）。编码器每类最多加载一次。
        geo_state.setdefault("_repaint_cache", {})

        def _repaint_sdedit(cls, fi, thick):
            key = (cls["name"], int(thick))
            if key not in geo_state["_repaint_cache"]:
                import torch.nn.functional as F
                from trellis.models import from_pretrained
                from core.topo_compose import band_slab_occupancy

                if "_ss_enc" not in geo_state:
                    geo_state["_ss_enc"] = from_pretrained(
                        "/root/gpufree-data/models/TRELLIS-image-large/ckpts/"
                        "ss_enc_conv3d_16l8_fp16"
                    ).to(device).eval()
                donor_grid = (
                    (int(real_world[0]), int(real_world[1]))
                    if border_pad else planar_grid
                )
                gx, gy = np.meshgrid(
                    np.arange(donor_grid[0]), np.arange(donor_grid[1]),
                    indexing="ij",
                )
                grid_cd = torch.zeros(
                    (donor_grid[0] * donor_grid[1], 4), dtype=torch.float64
                )
                # 供体始终在 canonical 世界采样；_filament_w 则接收 padded
                # 世界坐标，所以查询时补回 margin，基底尺寸仍跟随供体。
                grid_cd[:, 1] = torch.as_tensor(gx.reshape(-1) + border_pad)
                grid_cd[:, 2] = torch.as_tensor(gy.reshape(-1) + border_pad)
                w_grid = _filament_w(grid_cd, fi, cls).reshape(donor_grid)
                slab = band_slab_occupancy(w_grid, z_lo=26, z_hi=26 + int(thick))
                with torch.no_grad():
                    occ_in = torch.as_tensor(
                        slab, device=device, dtype=torch.float32
                    )[None, None]
                    z_slab = geo_state["_ss_enc"](occ_in)
                    mask = F.max_pool3d(occ_in, kernel_size=4, stride=4) > 0.5
                geo_state["_repaint_cache"][key] = {
                    "mode": "repaint", "z_init": z_slab, "mask": mask,
                    "t_start": 1.0,
                }
                print(
                    f"[geo_compose] repaint 基底：class {cls['name']} "
                    f"thick={thick} mask cells={int(mask.sum())}"
                )
            return geo_state["_repaint_cache"][key]

        # 供体缓存生成/加载（auto/union/assemble 共用；seed 阶梯与
        # gen_concept_donors.py 一致：seed+1000+fi·10000+di·7919）。
        # 探针供体设计（demo4 实测裁决）：donor 0 恒为纯概念（无 repaint）
        # 探针——测量必须度量概念自身几何；RePaint 占板把概念世界内容根本
        # 改变（river/road 实测极性全错，剔除占板 z 区间也救不回），故
        # auto 测量与 surface/appearance/union 通道一律用 plain 供体；
        # repaint 供体只在抬高型（assemble）路径生成/使用，缓存名加
        # _rp{thick} 与 plain 区分。
        def _ensure_donors(cls, cc, fi, k, repaint_cfg=None):
            rp_thick = int((repaint_cfg or {}).get("thick", 0))
            sdedit_arg = None
            if rp_thick > 0:
                sdedit_arg = _repaint_sdedit(cls, fi, rp_thick)
            out = []
            for di in range(k):
                use_rp = sdedit_arg is not None and di > 0
                tag = f"_rp{rp_thick}" if use_rp else ""
                dpath = os.path.join(
                    out_dir, "cache",
                    f"ss_class_{cls['name']}_donor{di}{tag}_coords.pt",
                )
                if os.path.isfile(dpath):
                    dc = torch.load(dpath, map_location="cpu", weights_only=True)
                    if border_pad:
                        # 供体缓存恒为 canonical 帧 → 移入 padded 帧使用
                        dc = dc.clone()
                        dc[:, 1] += border_pad
                        dc[:, 2] += border_pad
                else:
                    rcond = cc["cond"]
                    r_merged = stack_conds(
                        [{"cond": rcond, "neg_cond": cc["neg_cond"]}
                         for _ in active_ids]
                    )
                    seed_v = seed + 1000 + fi * 10000 + di * 7919
                    print(
                        f"[geo_compose] class {cls['name']} donor {di}{tag} "
                        f"concept SS seed={seed_v} ..."
                    )
                    if border_pad:
                        # 供体在 canonical 世界生成（缓存跨 run 共享），
                        # 采样后移入 padded 帧
                        from .window_grid import build_overlapping_windows as _bow

                        d_world = real_world
                        d_windows = _bow(
                            d_world,
                            window_size=windows[0].size,
                            overlap_ratio=overlap_ratio,
                        )
                    else:
                        d_world, d_windows = world_voxel, windows
                    r_ot = [rcond for _ in d_windows]
                    dc, vox_d, z_d = sample_ss_world_multidiffusion(
                        pipeline,
                        r_merged,
                        d_windows,
                        d_world,
                        active_planar,
                        sigma,
                        steps=ss_steps,
                        cfg_strength=cfg_strength,
                        cfg_interval=cfg_interval,
                        rescale_t=rescale_t,
                        voxel_to_world=voxel_to_world,
                        seed=seed_v,
                        one_hot_at_anchors=False,
                        anchor_ids=active_ids,
                        anchor_grid_positions=anchor_grid_positions,
                        cond_fusion="ot",
                        window_ot_conds=r_ot,
                        window_update=window_update,
                        topo_injector=None,
                        blend_schedule=None,
                        noise_screen=geo.get("concept_noise_screen"),
                        ss_ground_plane=None,
                        filament_guide=None,
                        sdedit=sdedit_arg if use_rp else None,
                    )
                    torch.save(dc.detach().cpu(), dpath)
                    if border_pad:
                        dc = dc.clone()
                        dc[:, 1] += border_pad
                        dc[:, 2] += border_pad
                    del vox_d, z_d, r_merged, r_ot
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                out.append(dc)
            return out

        pw_appearance = None  # [N,F] 外观通道各类的带场权重（循环后挂 guide）
        close_residual = bool(geo.get("close_residual", True))  # 默认开

        def _close_residual(cls, fi, *, fill_mode, served_grid):
            """骨架残余段闭合：沿带骨架对未达标柱列 run 按两侧实测柱顶插值填补
            （fill_mode=top 抬高型 / plate 贴地型）。只依赖骨架+实测统计量。"""
            from core.topo_compose import close_skeleton_gaps

            gx, gy = np.meshgrid(
                np.arange(planar_grid[0]), np.arange(planar_grid[1]),
                indexing="ij",
            )
            grid_cd = torch.zeros(
                (planar_grid[0] * planar_grid[1], 4), dtype=torch.float64
            )
            grid_cd[:, 1] = torch.as_tensor(gx.reshape(-1))
            grid_cd[:, 2] = torch.as_tensor(gy.reshape(-1))
            w_grid = _filament_w(grid_cd, fi, cls).reshape(planar_grid)
            out, prov_add, stats = close_skeleton_gaps(
                coords.detach().cpu().numpy(), w_grid, served_grid,
                band_thresh=0.5, ground_pct=geo_ground_pct, smooth_k=geo_smooth_k,
                fill_mode=fill_mode,
                plate_h=int(donors_cfg.get("plate_h", 2)),
                max_span=8, hard_cap=64, z_lo=0, z_hi=z_hi,
            )
            if stats["n_filled_cols"]:
                print(
                    f"[geo_compose] close_residual class {cls['name']}: "
                    f"+{stats['n_filled_cols']} cols "
                    f"(final_span={stats['final_span']}, mode={fill_mode})"
                )
            return (
                torch.as_tensor(np.ascontiguousarray(out), dtype=torch.int32).to(device),
                prov_add,
                stats,
            )

        for fi, (cls, cc) in enumerate(
            zip(geo_state["parsed"]["classes"], geo_state["class_conds"])
        ):
            geo_smc = geo.get("concept_smc")
            cond_mix = geo.get("concept_cond_mix") or {}
            donors_cfg = geo.get("compose_donors") or {}
            # 通道裁决（用户裁决：所有概念类统一走管线，配置只写 prompt+颜色）：
            # 显式 compose_donors.mode 优先；无 compose_donors 但有
            # concept_smc/screen → 旧 SMC/screen 路径（兼容）；否则 auto。
            mode_l = str(donors_cfg.get("mode", "")).lower()
            if not donors_cfg and (geo_smc or geo.get("concept_screen")):
                mode_l = ""  # 兼容：旧 SMC/screen 配置走单概念路径
            elif not mode_l:
                mode_l = "auto"
            if mode_l == "auto":
                from core.topo_compose import (
                    dispatch_concept_channel,
                    measure_donor_deviation,
                )

                k_auto = int(donors_cfg.get("k", 16))
                donors_pre = _ensure_donors(cls, cc, fi, k_auto)
                gx, gy = np.meshgrid(
                    np.arange(planar_grid[0]), np.arange(planar_grid[1]),
                    indexing="ij",
                )
                grid_cd = torch.zeros(
                    (planar_grid[0] * planar_grid[1], 4), dtype=torch.float64
                )
                grid_cd[:, 1] = torch.as_tensor(gx.reshape(-1))
                grid_cd[:, 2] = torch.as_tensor(gy.reshape(-1))
                w_grid_auto = _filament_w(grid_cd, fi, cls).reshape(planar_grid)
                # 测量一律用 plain 探针供体（donor 0 恒 plain）——实测证明
                # RePaint 占板对测量的污染无法靠剔除占板 z 区间修复
                # （river/road 极性全错），探针设计直接绕开。
                stats = measure_donor_deviation(
                    donors_pre, w_grid_auto, coords,
                    ground_pct=geo_ground_pct, smooth_k=geo_smooth_k,
                )
                mode_l = dispatch_concept_channel(stats)
                print(
                    f"[geo_compose] auto 分派 class {cls['name']}: "
                    f"top_dev p50={stats['top_dev_p50']:.2f} "
                    f"p90={stats['top_dev_p90']:.2f} "
                    f"(con_q90={stats['con_q90']:.1f} vs env_q90={stats['env_q90']:.1f}) "
                    f"polarity={stats['polarity']:+d} → {mode_l}"
                )
                donors_cfg = dict(donors_cfg)
                donors_cfg["k"] = k_auto
            # 构造连续曲面通道（surface_channel，默认开）：union（下凹）与
            # appearance（贴地）的几何步骤统一替代——基准曲面 + 极性偏移 +
            # 真替换，连续性由构造保证，不再需要桥接/闭合后处理。
            surface_on = bool(geo.get("surface_channel", True))
            if surface_on and mode_l in ("union", "appearance"):
                from core.topo_compose import (
                    compose_surface_channel,
                    measure_donor_deviation,
                )

                donors_s = _ensure_donors(
                    cls, cc, fi, int(donors_cfg.get("k", 16)),
                )
                gx, gy = np.meshgrid(
                    np.arange(planar_grid[0]), np.arange(planar_grid[1]),
                    indexing="ij",
                )
                grid_cd = torch.zeros(
                    (planar_grid[0] * planar_grid[1], 4), dtype=torch.float64
                )
                grid_cd[:, 1] = torch.as_tensor(gx.reshape(-1))
                grid_cd[:, 2] = torch.as_tensor(gy.reshape(-1))
                w_grid_s = _filament_w(grid_cd, fi, cls).reshape(planar_grid)
                stats_s = measure_donor_deviation(
                    donors_s, w_grid_s, coords,
                    ground_pct=geo_ground_pct, smooth_k=geo_smooth_k,
                )
                pol_s = int(stats_s["polarity"]) if mode_l == "union" else +1
                n0 = int(coords.shape[0])
                out_c, prov_s, st_s = compose_surface_channel(
                    coords.detach().cpu().numpy(),
                    w_grid_s,
                    polarity=pol_s,
                    depth_stats=stats_s,
                    ground_pct=geo_ground_pct,
                    smooth_k=geo_smooth_k,
                    clear_thresh=float(donors_cfg.get("clear_thresh", 0.5)),
                    max_dig=geo_max_dig if geo_max_dig is not None else 4.0,
                    plate_h=int(donors_cfg.get("plate_h", 2)),
                    z_lo=0,
                    z_hi=z_hi,
                    slope_cut=bool(geo.get("slope_cut", False)),
                    slope_lambda=float(geo.get("slope_lambda", 1.0)),
                    bank_h=float(geo.get("bank_h", 0.0)),
                    base_surface=str(geo.get("base_surface", "smooth")),
                    base_anchor=float(geo.get("base_anchor", 0.0)),
                    seam_cut=bool(geo.get("seam_cut", False)),
                    seam_kappa=float(geo.get("seam_kappa", 16.0)),
                    seam_delete_w=float(geo.get("seam_delete_w", 0.1)),
                    seam_wmin=float(geo.get("seam_wmin", 0.05)),
                    fill_down=bool(geo.get("fill_down", True)),
                )
                coords = torch.as_tensor(
                    np.ascontiguousarray(out_c), dtype=torch.int32
                ).to(device)
                if prov_on:
                    prov_cls[prov_s > 0] = fi
                if pol_s < 0:
                    # 下凹型类记录：其 provenance 壳层在 Pass B 用环境 cond
                    # 重染（岸唇是本地地形，见 prov 块三向分派）。
                    geo_state.setdefault("_neg_pol_fi", set()).add(fi)
                print(
                    f"[geo_compose] class {cls['name']} surface 通道 "
                    f"(polarity={pol_s:+d}, δ={st_s['delta']:.1f}, "
                    f"thick={st_s['thick']:.1f}): coords {n0}→{coords.shape[0]} "
                    f"概念柱={st_s['n_concept_cols']} 环境切除={st_s['n_env_dropped']}"
                )
                h0 = st_s.get("surface_h0")
                if h0:
                    sm = h0["summary"]
                    gaps = "; ".join(
                        f"{g[0]:.1f}@{g[1]}-{g[2]}" for g in h0["top_gaps"][:3]
                    )
                    print(
                        f"[geo_compose] H0 条形码: 分量={h0['n_components']} "
                        f"max={sm['max']:.2f} p95={sm['p95']:.2f} "
                        f"med={sm['median']:.2f} top断口: {gaps or '无'}"
                    )
                sm_info = st_s.get("seam")
                if sm_info:
                    print(
                        f"[geo_compose] 图割肩带: 能量={sm_info['energy']:.1f} "
                        f"L1={sm_info['n_label1']}/{sm_info['n_region']} "
                        f"(强制芯={sm_info['n_forced1']} 外环={sm_info['n_forced0']})"
                    )
                del donors_s, out_c, prov_s
                gc.collect()
                continue
            if mode_l == "appearance":
                # 贴地概念：带内清理（环境柱清出地面以上、留薄板）+ 重新上色。
                # 通用语义："概念表面即地面"——与 compose 的 env-yield 同族的
                # 零高度特例；clear_band=false 退回 v13b（纯上色）。
                plate_cols = None
                if bool(donors_cfg.get("clear_band", True)):
                    from core.topo_compose import clear_band_columns

                    w_cls = _filament_w(coords, fi, cls)
                    n0 = int(coords.shape[0])
                    coords = torch.as_tensor(
                        np.ascontiguousarray(
                            clear_band_columns(
                                coords.detach().cpu().numpy(),
                                w_cls,
                                grid_shape=planar_grid,
                                ground_pct=geo_ground_pct,
                                smooth_k=geo_smooth_k,
                                ground_keep=int(donors_cfg.get("ground_keep", 2)),
                                clear_thresh=float(donors_cfg.get("clear_thresh", 0.5)),
                            )
                        ),
                        dtype=torch.int32,
                    ).to(device)
                    print(
                        f"[geo_compose] class {cls['name']} clear_band: "
                        f"coords {n0}→{coords.shape[0]} "
                        f"(ground_keep={int(donors_cfg.get('ground_keep', 2))})"
                    )
                    if bool(donors_cfg.get("donor_plate", True)):
                        # 清出后露出的是从未当过表面的地壳，SLAT 外观承诺弱
                        # （白斑归因：hole_with_ss≈99%）→ 贴供体世界的地面
                        # 薄板（概念来源、全承诺上色）。通用：h∈[0,plate_h)。
                        from core.topo_compose import paste_donor_plate

                        donors_p = _ensure_donors(
                            cls, cc, fi, int(donors_cfg.get("k", 16))
                        )
                        dws = [_filament_w(dc, fi, cls) for dc in donors_p]
                        coords_np, prov_plate = paste_donor_plate(
                            coords.detach().cpu().numpy(),
                            donors_p,
                            dws,
                            grid_shape=planar_grid,
                            ground_pct=geo_ground_pct,
                            smooth_k=geo_smooth_k,
                            plate_h=int(donors_cfg.get("plate_h", 2)),
                            w_thresh=float(donors_cfg.get("clear_thresh", 0.5)),
                            z_lo=0,
                            z_hi=z_hi,
                        )
                        coords = torch.as_tensor(
                            np.ascontiguousarray(coords_np), dtype=torch.int32
                        ).to(device)
                        plate_cols = torch.as_tensor(
                            prov_plate, device=device
                        )
                        print(
                            f"[geo_compose] class {cls['name']} donor_plate: "
                            f"+{int((prov_plate > 0).sum())} 板体素 "
                            f"(plate_h={int(donors_cfg.get('plate_h', 2))})"
                        )
                        del donors_p, dws
                        gc.collect()
                if pw_appearance is None:
                    pw_appearance = np.zeros(
                        (coords.shape[0], len(geo_state["parsed"]["classes"])),
                        dtype=np.float32,
                    )
                if close_residual and plate_cols is not None:
                    served = (plate_cols.detach().cpu().numpy() > 0).any(axis=-1)
                    coords, prov_add, _st = _close_residual(
                        cls, fi, fill_mode="plate", served_grid=served
                    )
                # pw 在 coords 定稿后重算（闭合可能加柱；外观通道当前按单类
                # 使用——多类混合见 topo_explore 记录在案）
                pw_appearance = np.zeros(
                    (coords.shape[0], len(geo_state["parsed"]["classes"])),
                    dtype=np.float32,
                )
                pw_appearance[:, fi] = _filament_w(coords, fi, cls)
                plate_mask = plate_cols
                if plate_mask is not None:
                    ci = coords[:, 1].cpu().numpy()
                    cj = coords[:, 2].cpu().numpy()
                    ck = coords[:, 3].cpu().numpy()
                    on_plate = plate_mask[ci, cj, ck].cpu().numpy() > 0
                    pw_appearance[on_plate, fi] = 1.0  # 供体板全承诺
                if close_residual and plate_cols is not None and _st["n_filled_cols"]:
                    ci = coords[:, 1].cpu().numpy()
                    cj = coords[:, 2].cpu().numpy()
                    ck = coords[:, 3].cpu().numpy()
                    pw_appearance[prov_add[ci, cj, ck] > 0, fi] = 1.0
                print(
                    f"[geo_compose] class {cls['name']} appearance 通道："
                    "几何=环境（clear_band="
                    f"{bool(donors_cfg.get('clear_band', True))}），"
                    "外观经骨架带场进 SLAT"
                )
                continue
            mode_eff = mode_l
            union_k = int(donors_cfg.get("k", 16)) if mode_eff == "union" else 0
            if mode_eff == "assemble":
                # 方案 A：形态库 + 曲线装配——布局由构造保证，采样只供形态。
                # 从 donor 缓存收割 grown 段，沿骨架边装配出概念世界，
                # 再走单概念 compose（对齐/让位/max_dig/fill 语义不变）。
                from core.topo_assemble import (
                    assemble_band,
                    close_planar_gaps,
                    harvest_segments,
                )
                from core.topo_compose import band_paths

                asm_cache = os.path.join(
                    out_dir, "cache", f"ss_class_{cls['name']}_assembled_coords.pt"
                )
                if os.path.isfile(asm_cache):
                    coords_a = torch.load(
                        asm_cache, map_location="cpu", weights_only=True
                    )
                    print(
                        f"[geo_compose] class {cls['name']} assembled coords "
                        f"from cache N={coords_a.shape[0]}"
                    )
                else:
                    k_harv = int(donors_cfg.get("k", 16))
                    # 抬高型才用 repaint 供体：donor 0 恒 plain 探针混用，
                    # 1..k−1 为 _rp{thick} 缓存（缺失时按需生成）。
                    library = []
                    for dc in _ensure_donors(
                        cls, cc, fi, k_harv,
                        repaint_cfg=donors_cfg.get("repaint"),
                    ):
                        library += harvest_segments(
                            dc.detach().cpu().numpy(),
                            grid_shape=planar_grid,
                            ground_pct=geo_ground_pct,
                            smooth_k=geo_smooth_k,
                            min_growth=float(donors_cfg.get("min_growth", 4.0)),
                            min_cols=int(donors_cfg.get("min_cols", 8)),
                        )
                    if not library:
                        # 空库兜底：无 grown 段可收割（如概念世界全平）→ 回退 union
                        print(
                            f"[geo_compose] class {cls['name']} assemble "
                            "库为空（无 grown 段），回退 union"
                        )
                        mode_eff = "union"
                        union_k = int(donors_cfg.get("k", 16))
                if mode_eff == "assemble":
                    if not os.path.isfile(asm_cache):
                        # 带场网格（与 compose 同一场）
                        gx, gy = np.meshgrid(
                            np.arange(planar_grid[0]),
                            np.arange(planar_grid[1]),
                            indexing="ij",
                        )
                        grid_cd = torch.zeros(
                            (planar_grid[0] * planar_grid[1], 4), dtype=torch.float64
                        )
                        grid_cd[:, 1] = torch.as_tensor(gx.reshape(-1))
                        grid_cd[:, 2] = torch.as_tensor(gy.reshape(-1))
                        w_grid = _filament_w(grid_cd, fi, cls).reshape(planar_grid)
                        band_mask = w_grid > float(donors_cfg.get("band_thresh", 0.5))
                        edges = band_paths(band_mask)
                        z_ref = int(donors_cfg.get("z_ref", 26))
                        coords_a = assemble_band(
                            edges,
                            library,
                            z_ref=z_ref,
                            step=float(donors_cfg.get("step", 1.0)),
                            seed=seed,
                            grid_shape=planar_grid,
                        )
                        coords_a = close_planar_gaps(
                            coords_a,
                            band_mask,
                            iterations=int(donors_cfg.get("close_iter", 1)),
                            z_ref=z_ref,
                            fill_within_band=bool(donors_cfg.get("fill_within_band", True)),  # 默认开
                            default_height=int(donors_cfg.get("default_height", 8)),
                        )
                        torch.save(torch.as_tensor(coords_a), asm_cache)
                        print(
                            f"[geo_compose] class {cls['name']} assembled: "
                            f"library={len(library)} segs, edges={len(edges)}, "
                            f"N={coords_a.shape[0]} → {asm_cache}"
                        )
                    n_before = int(coords.shape[0])
                    w_env_c = _filament_w(coords, fi, cls)
                    w_con_c = _filament_w(
                        torch.as_tensor(coords_a), fi, cls
                    )
                    single_ret = compose_geometry(
                        coords,
                        coords_a,
                        w_env_c,
                        w_con_c,
                        grid_shape=planar_grid,
                        ground_pct=geo_ground_pct,
                        smooth_k=geo_smooth_k,
                        fill=geo_fill,
                        max_dig=None if geo_max_dig is None else float(geo_max_dig),
                        z_lo=0,
                        z_hi=z_hi,
                        return_prov=prov_on,
                    )
                    if prov_on:
                        composed, prov_fi = single_ret
                        prov_cls[prov_fi > 0] = fi
                    else:
                        composed = single_ret
                    coords = torch.as_tensor(
                        np.ascontiguousarray(composed), dtype=torch.int32
                    ).to(device)
                    print(
                        f"[geo_compose] class {cls['name']} assemble compose: "
                        f"{n_before} + assembled {coords_a.shape[0]} → "
                        f"{coords.shape[0]} voxels"
                    )
                    del coords_a, composed
                    gc.collect()
                    if close_residual:
                        from core.topo_compose import grown_column_grid

                        served = grown_column_grid(
                            coords.detach().cpu().numpy(), planar_grid,
                            ground_pct=geo_ground_pct, smooth_k=geo_smooth_k,
                            min_growth=float(donors_cfg.get("min_growth", 4.0)),
                        )
                        coords, prov_add, _st = _close_residual(
                            cls, fi, fill_mode="top", served_grid=served
                        )
                        if prov_on and _st["n_filled_cols"]:
                            prov_cls[prov_add > 0] = fi
                    continue  # 跳过供体/单概念路径
            if union_k > 0:
                # 多供体并集复合：K 个独立概念世界按柱取并集（v1 逐柱最高）。
                # 选择已无意义——concept_smc / concept_screen 在本模式忽略。
                if geo_smc or geo.get("concept_screen"):
                    print(
                        "[geo_compose] note: union donors 模式下 "
                        "concept_smc/concept_screen 忽略（不再选择，直接并集）"
                    )
                from core.topo_compose import compose_geometry_union

                donor_coords = _ensure_donors(cls, cc, fi, union_k)
                donor_ws = [_filament_w(dc, fi, cls) for dc in donor_coords]
                n_before = int(coords.shape[0])
                w_env_c = _filament_w(coords, fi, cls)
                union_ret = compose_geometry_union(
                    coords,
                    donor_coords,
                    w_env_c,
                    donor_ws,
                    grid_shape=planar_grid,
                    ground_pct=geo_ground_pct,
                    smooth_k=geo_smooth_k,
                    fill=geo_fill,
                    max_dig=None if geo_max_dig is None else float(geo_max_dig),
                    select=str(donors_cfg.get("select", "polarity")),
                    switch_penalty=float(donors_cfg.get("switch_penalty", 3.0)),
                    lateral_inherit=bool(donors_cfg.get("lateral_inherit", False)),
                    jump_weight=float(donors_cfg.get("jump_weight", 0.5)),
                    height_weight=float(donors_cfg.get("height_weight", 0.3)),
                    bridge_max_span=int(donors_cfg.get("bridge_max_span", 8)),  # 默认 8
                    z_lo=0,
                    z_hi=z_hi,
                    return_prov=prov_on,
                )
                if prov_on:
                    composed, donor_map, prov_fi = union_ret
                    prov_cls[prov_fi > 0] = fi  # 后类覆盖先类（与几何一致）
                else:
                    composed, donor_map = union_ret
                np.save(
                    os.path.join(out_dir, "cache", f"donor_map_{cls['name']}.npy"),
                    donor_map,
                )
                coords = torch.as_tensor(
                    np.ascontiguousarray(composed), dtype=torch.int32
                ).to(device)
                n_served = int((donor_map >= 0).sum())
                print(
                    f"[geo_compose] class {cls['name']} union compose: "
                    f"{n_before} + {union_k} donors → {coords.shape[0]} voxels; "
                    f"供体覆盖柱={n_served} "
                    f"供体分布={np.bincount(donor_map[donor_map >= 0], minlength=union_k).tolist()}"
                )
                del donor_coords, donor_ws, composed
                gc.collect()
                continue  # 跳过单供体路径
            smc_tag = ""
            if geo_smc:
                # 缓存键含 SMC 参数与种子，避免误用 screen / 无 smc 的旧缓存。
                _la = geo_smc.get("lookahead") or {}
                _la_tag = ""
                if _la.get("enabled"):
                    _la_tag = (
                        f"la{max(1, int(_la.get('step_divisor', 2)))}"
                        f"x{max(1, int(_la.get('samples', 1)))}"
                    )
                _cw = float(geo_smc.get("cont_weight", 0.0))
                _cw_tag = f"c{_cw:g}" if _cw > 0 else ""
                smc_tag = (
                    f"_smcK{int(geo_smc.get('particles', 6))}"
                    f"b{float(geo_smc.get('beta', 10.0)):g}"
                    f"{'lad2' if geo_smc.get('seed_ladder') else ''}"
                    f"{_la_tag}{_cw_tag}"
                    f"s{seed + 1000 + fi}"
                )
            mix_tag = ""
            if cond_mix.get("enabled"):
                mix_tag = f"_mixp{float(cond_mix.get('w_power', 1.0)):g}"
            cache_path = os.path.join(
                out_dir, "cache", f"ss_class_{cls['name']}{mix_tag}{smc_tag}_coords.pt"
            )
            if os.path.isfile(cache_path):
                coords_c = torch.load(
                    cache_path, map_location="cpu", weights_only=True
                )
                print(
                    f"[geo_compose] class {cls['name']} SS coords from cache "
                    f"N={coords_c.shape[0]}"
                )
            else:
                # 全窗单 cond（OT 列表恒等，无需真跑 OT）。
                # geo.concept_smc：twisted Feynman–Kac，采样内部按带内覆盖
                # 扭转粒子（取代盲拒绝采样）；否则退回 concept_screen 锦标赛。
                # geo.concept_cond_mix：带场注入文本条件——带外用 bg_prompt
                # （中性空地表）cond 为基，带内按同一带场 w 凸混概念 cond，
                # 让概念世界的物体沿带生长（把散斑候选变成连续候选）。
                rcond = cc["cond"]
                cond_mix = geo.get("concept_cond_mix") or {}
                mix_on = bool(cond_mix.get("enabled", False))
                mix_guide = None
                base_cond, base_neg = rcond, cc["neg_cond"]
                if mix_on:
                    bg_prompt = cls.get("bg_prompt") or cond_mix.get("bg_prompt") \
                        or "flat empty ground, aerial terrain map"
                    bg = pipeline.get_cond([str(bg_prompt)])
                    base_cond = bg["cond"].to(device)
                    base_neg = bg["neg_cond"].to(device)
                    print(
                        f"[geo_compose] class {cls['name']} cond_mix ON — "
                        f"bg_prompt={str(bg_prompt)[:60]}... "
                        f"w_power={float(cond_mix.get('w_power', 1.0))}"
                    )
                r_merged = stack_conds(
                    [{"cond": base_cond, "neg_cond": base_neg} for _ in active_ids]
                )
                r_ot = [base_cond for _ in windows]

                def _run_concept_ss(seed_v, smc_arg=None):
                    return sample_ss_world_multidiffusion(
                        pipeline,
                        r_merged,
                        windows,
                        world_voxel,
                        active_planar,
                        sigma,
                        steps=ss_steps,
                        cfg_strength=cfg_strength,
                        cfg_interval=cfg_interval,
                        rescale_t=rescale_t,
                        voxel_to_world=voxel_to_world,
                        seed=seed_v,
                        one_hot_at_anchors=False,
                        anchor_ids=active_ids,
                        anchor_grid_positions=anchor_grid_positions,
                        cond_fusion="ot",
                        window_ot_conds=r_ot,
                        window_update=window_update,
                        topo_injector=None,
                        blend_schedule=None,
                        noise_screen=geo.get("concept_noise_screen"),
                        ss_ground_plane=None,
                        filament_guide=mix_guide,
                        smc=smc_arg,
                    )

                if geo_smc or mix_on:
                    # 与复合同一地图带场：稠密 [X,Y] 软权重图（SMC 打分与
                    # cond_mix 的 mix 场共用，逐点一致）。
                    gx, gy = np.meshgrid(
                        np.arange(planar_grid[0]),
                        np.arange(planar_grid[1]),
                        indexing="ij",
                    )
                    grid_cd = torch.zeros(
                        (planar_grid[0] * planar_grid[1], 4), dtype=torch.float64
                    )
                    grid_cd[:, 1] = torch.as_tensor(gx.reshape(-1))
                    grid_cd[:, 2] = torch.as_tensor(gy.reshape(-1))
                    w_grid = _filament_w(grid_cd, fi, cls).reshape(planar_grid)
                if mix_on:
                    from core.topo_field import DenseWeightField

                    mix_guide = {
                        "field": DenseWeightField(
                            w_grid,
                            voxel_to_world=voxel_to_world,
                            w_power=float(cond_mix.get("w_power", 1.0)),
                        ),
                        "conds": [rcond],
                        "mode": "mix",
                    }
                    smc_arg = {
                        "particles": int(geo_smc.get("particles", 6)),
                        "resample_fracs": tuple(
                            geo_smc.get("resample_fracs", (0.4, 0.6, 0.8))
                        ),
                        "beta": float(geo_smc.get("beta", 10.0)),
                        "ess_frac": float(geo_smc.get("ess_frac", 0.5)),
                        "seed_ladder": bool(geo_smc.get("seed_ladder", False)),
                        "lookahead": geo_smc.get("lookahead"),
                        "cont_weight": float(geo_smc.get("cont_weight", 0.0)),
                        "chunk": int(geo_smc.get("chunk", 8)),
                        "planar_weights": w_grid,
                        "ground_pct": geo_ground_pct,
                        "smooth_k": geo_smooth_k,
                        "min_growth": float(geo_smc.get("min_growth", 4.0)),
                    }
                    seed_v = seed + 1000 + fi
                    print(
                        f"[geo_compose] class {cls['name']} concept SS via "
                        f"twisted SMC K={smc_arg['particles']} "
                        f"beta={smc_arg['beta']} "
                        f"fracs={smc_arg['resample_fracs']} seed={seed_v} ..."
                    )
                    coords_c, vox_c, z_c = _run_concept_ss(seed_v, smc_arg=smc_arg)
                    torch.save(coords_c.detach().cpu(), cache_path)
                    print(
                        f"[geo_compose] class {cls['name']} concept SS (SMC) done "
                        f"N={coords_c.shape[0]} → {cache_path}"
                    )
                    del vox_c, z_c
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    # fallback：geo.concept_screen 种子锦标赛（拒绝采样）。
                    screen = geo.get("concept_screen") or {}
                    max_tries = max(1, int(screen.get("max_tries", 1)))
                    min_cov = float(screen.get("min_coverage", 0.0))
                    min_growth = float(screen.get("min_growth", 4.0))
                    best_coords = None
                    best_cov = -1.0
                    for try_i in range(max_tries):
                        seed_v = seed + 1000 + fi + try_i * 7919
                        print(
                            f"[geo_compose] class {cls['name']} concept SS "
                            f"seed={seed_v} (try {try_i + 1}/{max_tries}) ..."
                        )
                        coords_t, vox_t, z_t = _run_concept_ss(seed_v)
                        if screen:
                            m = band_growth_coverage(
                                coords_t,
                                _filament_w(coords_t, fi, cls),
                                grid_shape=planar_grid,
                                ground_pct=geo_ground_pct,
                                smooth_k=geo_smooth_k,
                                min_growth=min_growth,
                            )
                            print(
                                f"[geo_compose] class {cls['name']} try {try_i}: "
                                f"band growth coverage={m['coverage']:.3f} "
                                f"({m['n_grown']}/{m['n_band_cols']}) "
                                f"h_max p50={m['h_max_median']:.1f} "
                                f"p90={m['h_max_p90']:.1f} N={coords_t.shape[0]}"
                            )
                            if m["coverage"] > best_cov:
                                best_cov = m["coverage"]
                                best_coords = coords_t
                            stop = m["coverage"] >= min_cov
                        else:
                            best_coords = coords_t
                            stop = True
                        del vox_t, z_t
                        if coords_t is not best_coords:
                            del coords_t
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        if stop:
                            break
                    coords_c = best_coords
                    torch.save(coords_c.detach().cpu(), cache_path)
                    print(
                        f"[geo_compose] class {cls['name']} concept SS done "
                        f"N={coords_c.shape[0]} best_coverage={best_cov:.3f} "
                        f"→ {cache_path}"
                    )
                del r_merged, r_ot
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            n_before = int(coords.shape[0])
            w_env_c = _filament_w(coords, fi, cls)
            w_con_c = _filament_w(coords_c, fi, cls)
            composed = compose_geometry(
                coords,
                coords_c,
                w_env_c,
                w_con_c,
                grid_shape=planar_grid,
                ground_pct=geo_ground_pct,
                smooth_k=geo_smooth_k,
                fill=geo_fill,
                max_dig=None if geo_max_dig is None else float(geo_max_dig),
                z_lo=0,
                z_hi=z_hi,
            )
            coords = torch.as_tensor(
                np.ascontiguousarray(composed), dtype=torch.int32
            ).to(device)
            print(
                f"[geo_compose] class {cls['name']} composed: {n_before} + "
                f"concept {coords_c.shape[0]} → {coords.shape[0]} voxels "
                f"(voxels w>.5 env={int((w_env_c > 0.5).sum())} "
                f"con={int((w_con_c > 0.5).sum())})"
            )
            del coords_c, composed
            gc.collect()

        if pw_appearance is not None and "point_weights" not in filament_guide:
            filament_guide["point_weights"] = torch.as_tensor(
                pw_appearance, device=device, dtype=torch.float32
            )
            print(
                "[geo_compose] appearance point_weights 挂载 SLAT "
                f"（voxels w>.5={int((pw_appearance > 0.5).sum())}）"
            )
        env_bleed_cfg = _resolve_env_bleed_cfg(geo)
        if env_bleed_cfg and float(env_bleed_cfg.get("strength", 0.0)) > 0.0:
            filament_guide["env_bleed"] = env_bleed_cfg
            print(
                f"[geo_compose] env_bleed ON: strength="
                f"{float(env_bleed_cfg.get('strength', 0.0))} "
                f"t∈[{float(env_bleed_cfg.get('t_lo', 0.0))},"
                f"{float(env_bleed_cfg.get('t_hi', 1.0))}]"
            )
        if prov_on:
            if prov_cls is None or int((prov_cls >= 0).sum()) == 0:
                print("[geo_compose] warn: slat_provenance 开但无 provenance（非 union？），回退带场")
            else:
                from core.topo_compose import provenance_point_weights

                dilate = int(prov_cfg.get("dilate", 0))
                dilate_w = float(prov_cfg.get("dilate_weight", 0.5))
                F = len(geo_state["parsed"]["classes"])
                pw = provenance_point_weights(
                    prov_cls, coords, F, dilate=dilate, dilate_weight=dilate_w
                )
                filament_guide["point_weights"] = torch.as_tensor(
                    pw, device=device, dtype=torch.float32
                )
                # 壳层（dilate>0）是给 Pass B 用概念条件重染的过渡带——阈值
                # 降到 >0 让壳层解钉；dilate=0 时权重恰为 0/1，>0 与 >0.5
                # 等价（assemble/旧外观通道路径不设此键，默认 0.5 不变）。
                filament_guide["pin_thresh"] = 0.0 if dilate > 0 else 0.5
                # 三向分派（下凹型）：壳层体素 = 本地地形——Pass B 用**环境
                # cond**（该窗 OT 条件，与 Pass A 同来源）重染而非概念 cond
                # （水 cond 的 specular 高光会沿壳层继承成白边，demo5 实测
                # white 8,840≈8,812 无效）。仅 polarity<0 的类生效。
                neg_fi = sorted(geo_state.get("_neg_pol_fi") or ())
                if dilate > 0 and neg_fi:
                    from core.topo_compose import provenance_shell_volume

                    shell_vol = provenance_shell_volume(prov_cls, neg_fi, dilate)
                    sx = np.clip(coords[:, 1].cpu().numpy(), 0, shell_vol.shape[0] - 1)
                    sy = np.clip(coords[:, 2].cpu().numpy(), 0, shell_vol.shape[1] - 1)
                    sz = np.clip(coords[:, 3].cpu().numpy(), 0, shell_vol.shape[2] - 1)
                    shell_mask = torch.as_tensor(
                        shell_vol[sx, sy, sz], device=device, dtype=torch.bool
                    )
                    filament_guide["shell_env_mask"] = shell_mask
                    print(
                        f"[geo_compose] 三向分派：壳层体素 {int(shell_mask.sum())} "
                        f"用环境 cond 重染（polarity<0 类 {neg_fi}）"
                    )
                _prov_save = (
                    prov_cls[border_pad:-border_pad, border_pad:-border_pad, :]
                    if border_pad and prov_cls is not None
                    else prov_cls
                )
                torch.save(
                    _prov_save, os.path.join(out_dir, "cache", "provenance_map.pt")
                )
                n_con = int((pw.max(axis=1) > 0).sum())
                print(
                    f"[geo_compose] slat_provenance ON: 概念体素 {n_con}/"
                    f"{coords.shape[0]} ({n_con / coords.shape[0] * 100:.1f}%) "
                    f"dilate={dilate} dilate_w={dilate_w}"
                )

        torch.save(
            _canon_coords(coords).detach().cpu(), os.path.join(out_dir, "cache", "world_coords.pt")
        )
        print(
            f"[geo_compose] composed coords N={coords.shape[0]} "
            f"(env backup → cache/world_coords_env.pt; world_coords.pt overwritten)"
        )

    if post_active:
        for _n in ("slat_flow_model", "slat_decoder_gs", "slat_decoder_rf", "slat_decoder_mesh"):
            if _n in pipeline.models:
                pipeline.models[_n].to(device)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[L4] SLAT models restored to GPU; MiB {torch.cuda.memory_allocated()/2**20:.0f}")

    print(
        f"[strict] SLAT Multidiffusion steps={slat_steps} cond_fusion={slat_cond_fusion}"
    )
    slat_coord_noise = bool(morphing_params.get("slat_coord_noise", False))
    slat_noise_audit = {} if morphing_params.get("audit_stage_noise") else None
    if slat_coord_noise and is_dual:
        raise ValueError("slat_coord_noise currently supports plain or geo_compose worlds only")
    neg_slat = None
    neg_prompt_slat = morphing_params.get("neg_prompt_slat")
    neg_slat_scope = str(morphing_params.get("neg_prompt_slat_scope", "all")).lower()
    if neg_prompt_slat:
        with torch.no_grad():
            # Encode the negative phrase as a normal text cond, then use it as
            # CFG negative (replacing TRELLIS null_cond) for SLAT only.
            neg_slat = pipeline.get_cond([str(neg_prompt_slat)])["cond"].to(device)
        print(
            f"[strict] neg_prompt_slat={str(neg_prompt_slat)[:80]}... "
            f"scope={neg_slat_scope}"
        )

    if reuse_slat is not None:
        import trellis.modules.sparse as sp

        slat = sp.SparseTensor(
            feats=reuse_slat["feats"].to(device=device),
            coords=reuse_slat["coords"].to(device=device).int(),
        )
        print(f"[strict] reuse SLAT N={slat.feats.shape[0]} (skip SLAT sampling)")
    elif is_dual:
        import trellis.modules.sparse as sp
        from core.topo_field import skeleton_distance_weights

        n_world = coords.shape[0]
        planar_cpu = coords[:, 1:3].detach().double().cpu() * voxel_to_world - pad_phys

        def _run_world_slat(world_merged, world_ot, *, seed_v):
            out = sample_slat_world_multidiffusion(
                pipeline,
                world_merged,
                coords,
                windows,
                active_planar,
                slat_sigma_planar,
                steps=slat_steps,
                cfg_strength=(
                    float(slat_cfg_strength_ov)
                    if slat_cfg_strength_ov is not None
                    else cfg_strength
                ),
                cfg_interval=(
                    tuple(slat_cfg_interval_ov)
                    if slat_cfg_interval_ov is not None
                    else cfg_interval
                ),
                rescale_t=rescale_t,
                voxel_to_world=voxel_to_world,
                seed=seed_v,
                one_hot_at_anchors=one_hot_at_anchors,
                anchor_ids=active_ids,
                anchor_grid_positions=anchor_grid_positions,
                cond_fusion=cond_fusion,
                window_ot_conds=world_ot,
                window_update=window_update,
                topo_injector=None,
                filament_guide=None,
                neg_cond_override=None,
            )
            if not torch.equal(out.coords, coords):
                raise RuntimeError("dual_blend SLAT returned different coords")
            return out

        # 1) Environment SLAT.
        slat_env = _run_world_slat(
            merged, window_ot_conds_slat, seed_v=seed + 1
        )
        print(f"[dual_blend] env SLAT N={n_world}")

        # 2) One SLAT per filament class (every anchor position carries the
        # same class cond; its OT per window is then trivially that cond).
        class_slats = []
        class_weights = []
        for fi, (cls, cc) in enumerate(
            zip(dual_state["parsed"]["classes"], dual_state["class_conds"])
        ):
            rcond = cc["cond"]
            rneg = cc["neg_cond"]
            r_dicts = [{"cond": rcond, "neg_cond": rneg} for _ in active_ids]
            r_merged = stack_conds(r_dicts)
            identical = all(
                torch.equal(rcond, r_merged["cond"][k:k + 1])
                for k in range(len(active_ids))
            )
            if identical:
                r_ot = [rcond for _ in windows]
            else:
                from core.ot_cond_fusion import precompute_window_ot_conds

                ot_kwargs = {
                    "max_iter": int(morphing_params.get("ot_max_iter", 20)),
                    "method": str(morphing_params.get("ot_method", "auto")),
                    "sinkhorn_epsilon": float(
                        morphing_params.get("ot_sinkhorn_epsilon", 0.05)
                    ),
                }
                r_ot = precompute_window_ot_conds(
                    r_merged["cond"],
                    windows,
                    active_planar,
                    slat_sigma_planar,
                    voxel_to_world=voxel_to_world,
                    one_hot_at_anchors=one_hot_at_anchors,
                    anchor_ids=active_ids,
                    anchor_grid_positions=anchor_grid_positions,
                    ot_kwargs=ot_kwargs,
                )
                ot_c_dir = os.path.join(out_dir, "cache", f"ot_conds_{cls['name']}")
                os.makedirs(ot_c_dir, exist_ok=True)
                for wi, c_ot in enumerate(r_ot):
                    torch.save(c_ot.detach().cpu(), os.path.join(ot_c_dir, f"win_{wi}.pt"))
            slat_c = _run_world_slat(r_merged, r_ot, seed_v=seed + 1)
            class_slats.append(slat_c)

            if float(filaments_cfg.get("half_width", 0.0)) > 0.0:
                w_c = skeleton_distance_weights(
                    filaments_cfg["image"],
                    cls.get("color", "black"),
                    planar_cpu.numpy(),
                    extent=dual_state["extent"],
                    flip_y=bool(filaments_cfg.get("flip_y", True)),
                    half_width=float(filaments_cfg["half_width"]),
                    shoulder=float(filaments_cfg.get("shoulder", 2.0)),
                    color_tol=float(filaments_cfg.get("color_tol", 0.25)),
                    width_from_ink=bool(filaments_cfg.get("width_from_ink", False)),
                    width_scale=float(filaments_cfg.get("width_scale", 1.0)),
                    min_half_width=float(filaments_cfg.get("min_half_width", 0.0)),
                )
            else:
                w_c = dual_state["field"].at_points(
                    np.clip(planar_cpu.numpy(), 0.0, dual_state["extent"]))[:, fi]
                w_c = w_c ** float(filaments_cfg.get("w_power", 1.0))
            if border_pad:
                _in = ((planar_cpu.numpy() >= 0.0)
                       & (planar_cpu.numpy() <= dual_state["extent"])).all(axis=1)
                w_c = np.where(_in, w_c, 0.0)
            class_weights.append(torch.as_tensor(w_c, device=device, dtype=slat_env.feats.dtype))
            print(
                f"[dual_blend] class {cls['name']} SLAT done; "
                f"points w>.5={int((w_c > 0.5).sum())}"
            )
            del r_merged
            gc.collect()

        # 3) Do NOT midpoint-blend feats. Keep the env SLAT as the single
        # decode input and hand the decoder the per-class SLATs + per-point
        # weight matrix; it blends the COLOR logits across worlds only, so
        # geometry/opacity stay env (probe v8: variant D).
        W_mat = torch.stack(class_weights, dim=1)  # [N,F]
        class_feats = torch.stack([s.feats for s in class_slats], dim=0)  # [F,N,8]
        slat = slat_env
        dual_decode = {
            "class_feats": class_feats,   # [F,N,8] device, coords order
            "weights": W_mat,            # [N,F] device
            "blend_attrs": list(filaments_cfg.get("blend_attrs", ["color"])),
            "w_max": float(filaments_cfg.get("w_max", 1.0)),
        }

        os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
        torch.save(
            {"feats": slat_env.feats.detach().cpu(), "coords": slat_env.coords.detach().cpu()},
            os.path.join(out_dir, "cache", "world_slat.pt"),
        )
        torch.save(
            {
                "feats": slat_env.feats.detach().cpu(),
                "coords": slat_env.coords.detach().cpu(),
            },
            os.path.join(out_dir, "cache", "world_slat_env.pt"),
        )
        for cls, slat_c in zip(dual_state["parsed"]["classes"], class_slats):
            torch.save(
                {
                    "feats": slat_c.feats.detach().cpu(),
                    "coords": slat_c.coords.detach().cpu(),
                },
                os.path.join(out_dir, "cache", f"world_slat_class_{cls['name']}.pt"),
            )
        torch.save(W_mat.detach().cpu(), os.path.join(out_dir, "cache", "dual_weights.pt"))
        print(
            f"[dual_blend] env SLAT as decode base N={n_world} classes={class_feats.shape[0]} "
            f"w mean={float(W_mat.mean()):.3f} points any_w>.5="
            f"{int((W_mat.max(dim=1).values > 0.5).sum())}"
        )
    elif is_geo:
        # v9：单次 SLAT 跑在复合 coords 上，filament mix 只提供带内概念外观；
        # 几何已由复合 coords 锚定。支持 filaments.slat_* 覆盖（同 dual_blend）。
        # appearance_blend="oneway"（filaments.geo）：两阶段单向融合——
        # Pass A 纯环境 SLAT 定干净基准，Pass B 把 env 体素逐步钉回 Pass A
        # 的重噪声态，概念体素在环境上下文中用概念 cond 去噪（边界融合，
        # env 零污染）。
        oneway = bool(geo_state and str(geo_state["geo"].get("appearance_blend", "")).lower() == "oneway")
        slat_kwargs = dict(
            steps=slat_steps,
            cfg_strength=(
                float(slat_cfg_strength_ov)
                if slat_cfg_strength_ov is not None
                else cfg_strength
            ),
            cfg_interval=(
                tuple(slat_cfg_interval_ov)
                if slat_cfg_interval_ov is not None
                else cfg_interval
            ),
            rescale_t=rescale_t,
            voxel_to_world=voxel_to_world,
            seed=seed + 1,
            one_hot_at_anchors=one_hot_at_anchors,
            anchor_ids=active_ids,
            anchor_grid_positions=anchor_grid_positions,
            cond_fusion=slat_cond_fusion,
            window_ot_conds=window_ot_conds_slat,
            window_update=window_update,
            topo_injector=topo_injector,
            blend_schedule=slat_schedule,
            velocity_conflict=slat_conflict,
            slat_pin_windows=morphing_params.get("slat_pin_windows"),
            neg_cond_override=neg_slat,
            neg_override_scope=neg_slat_scope,
            coord_noise=slat_coord_noise,
            world_voxel=world_voxel,
        )
        if oneway:
            print("[slat] oneway appearance blend: Pass A (pure env) ...")
            slat_a = sample_slat_world_multidiffusion(
                pipeline, merged, coords, windows, active_planar,
                slat_sigma_planar, filament_guide=None, **slat_kwargs,
            )
            # 概念体素掩码：provenance/point_weights 驱动（通用，无类分支）
            pw = (filament_guide or {}).get("point_weights")
            if pw is not None:
                # pin_thresh：默认 0.5；provenance 壳层（dilate>0）时降到 0
                # 使壳层体素解钉、随概念条件重染（见 prov 块注释）。
                pin_thresh = float((filament_guide or {}).get("pin_thresh", 0.5))
                concept_mask = _concept_pin_mask(pw, pin_thresh)
            else:
                planar = coords[:, 1:3].detach().double().cpu().numpy() * voxel_to_world
                w_all = filament_guide["field"].at_points(planar) if filament_guide else np.zeros(coords.shape[0])
                concept_mask = torch.as_tensor(
                    (w_all.max(axis=1) if getattr(w_all, "ndim", 1) > 1 else w_all) > 0.5
                )
            env_mask = ~concept_mask.to(device)
            print(
                f"[slat] oneway Pass B: concept={int(concept_mask.sum())} "
                f"pinned env={int(env_mask.sum())}"
            )
            slat = sample_slat_world_multidiffusion(
                pipeline, merged, coords, windows, active_planar,
                slat_sigma_planar, filament_guide=filament_guide,
                slat_pin={"ref_feats": slat_a.feats.detach(), "mask": env_mask},
                **slat_kwargs,
            )
            del slat_a
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            slat = sample_slat_world_multidiffusion(
                pipeline,
                merged,
                coords,
                windows,
                active_planar,
                slat_sigma_planar,
                filament_guide=filament_guide,
                **slat_kwargs,
            )
        os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
        torch.save(
            {"feats": slat.feats.detach().cpu(), "coords": slat.coords.detach().cpu()},
            os.path.join(out_dir, "cache", "world_slat.pt"),
        )
    else:
        slat = sample_slat_world_multidiffusion(
            pipeline,
            merged,
            coords,
            windows,
            active_planar,
            sigma,
            steps=slat_steps,
            cfg_strength=cfg_strength,
            cfg_interval=cfg_interval,
            rescale_t=rescale_t,
            voxel_to_world=voxel_to_world,
            seed=seed + 1,
            one_hot_at_anchors=one_hot_at_anchors,
            anchor_ids=active_ids,
            anchor_grid_positions=anchor_grid_positions,
            cond_fusion=slat_cond_fusion,
            window_ot_conds=window_ot_conds_slat,
            window_update=window_update,
            topo_injector=topo_injector,
            blend_schedule=slat_schedule,
            velocity_conflict=slat_conflict,
            slat_pin_windows=morphing_params.get("slat_pin_windows"),
            filament_guide=filament_guide,
            neg_cond_override=neg_slat,
            neg_override_scope=neg_slat_scope,
            coord_noise=slat_coord_noise,
            world_voxel=world_voxel,
            noise_audit=slat_noise_audit,
        )
        os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
        torch.save(
            {"feats": slat.feats.detach().cpu(), "coords": slat.coords.detach().cpu()},
            os.path.join(out_dir, "cache", "world_slat.pt"),
        )
        if slat_noise_audit is not None:
            init_feats = slat_noise_audit.pop("init_feats", None)
            init_coords = slat_noise_audit.pop("init_coords", None)
            if init_feats is not None:
                torch.save(
                    {"feats": init_feats, "coords": init_coords},
                    os.path.join(out_dir, "cache", "slat_init_noise.pt"),
                )
            with open(os.path.join(out_dir, "debug", "slat_noise.json"), "w", encoding="utf-8") as f:
                json.dump(slat_noise_audit, f, indent=2)

    # Baseline (2026-09-25): logit_blend + emit overlap + coverage σ=0.10.
    # Planar y is written to PLY z with a minus. See 开发/AnchorWorld协作手册.md 文首.
    decode_mode = str(morphing_params.get("decode_mode", "voronoi"))
    if decode_mode == "global":
        scene_ply = decode_slat_world_global(
            pipeline,
            slat,
            coords,
            windows,
            out_dir,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            flip_y=flip_y,
            world_voxel=world_voxel,
            halo=int(morphing_params.get("global_halo", 8)),
        )
    elif decode_mode == "overlap":
        scene_ply = decode_slat_windows_overlap(
            pipeline,
            slat,
            coords,
            windows,
            out_dir,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            flip_y=flip_y,
            kernel_sigma_local=float(morphing_params.get("overlap_kernel_sigma", 0.03)),
            min_opacity=float(morphing_params.get("overlap_min_opacity", 0.01)),
            opacity_mode=str(morphing_params.get("overlap_opacity_mode", "multiply")),
        )
    elif decode_mode == "logit_blend":
        from .decode_logit_blend import decode_slat_windows_logit_blend

        scene_ply = decode_slat_windows_logit_blend(
            pipeline,
            slat,
            coords,
            windows,
            out_dir,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            flip_y=flip_y,
            world_voxel=world_voxel,
            sigma_vox=float(morphing_params.get("logit_blend_sigma", 16.0)),
            emit_mode=str(morphing_params.get("logit_blend_emit", "overlap")),
            kernel_sigma_local=float(morphing_params.get("overlap_kernel_sigma", 0.03)),
            min_opacity=float(morphing_params.get("overlap_min_opacity", 0.01)),
            opacity_mode=str(morphing_params.get("overlap_opacity_mode", "multiply")),
            axis1_low_fade=float(morphing_params.get("logit_blend_axis1_low_fade", 0.0)),
            ground_align=morphing_params.get("ground_align"),
            drop_underside=morphing_params.get("drop_underside"),
            dual_decode=dual_decode,
        )
    elif decode_mode == "center_blend":
        from .decode_center_blend import decode_slat_windows_center_blend

        scene_ply = decode_slat_windows_center_blend(
            pipeline,
            slat,
            coords,
            windows,
            out_dir,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            flip_y=flip_y,
            band=float(morphing_params.get("center_blend_band", 4.0)),
            temp=(
                None
                if morphing_params.get("center_blend_temp") is None
                else float(morphing_params["center_blend_temp"])
            ),
            blend_geometry=bool(morphing_params.get("center_blend_geometry", False)),
        )
    elif decode_mode == "seam_center":
        from .decode_seam_center import decode_slat_windows_seam_center

        scene_ply = decode_slat_windows_seam_center(
            pipeline,
            slat,
            coords,
            windows,
            out_dir,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            flip_y=flip_y,
            band=float(morphing_params.get("seam_center_band", 8.0)),
        )
    elif decode_mode == "core_halo":
        scene_ply = decode_slat_windows_core_halo(
            pipeline,
            slat,
            coords,
            windows,
            out_dir,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            flip_y=flip_y,
        )
    elif decode_mode == "tile":
        scene_ply = decode_slat_windows_tile(
            pipeline,
            slat,
            coords,
            windows,
            out_dir,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            flip_y=flip_y,
            world_voxel=world_voxel,
        )
    else:
        scene_ply = decode_slat_windows_voronoi(
            pipeline,
            slat,
            coords,
            windows,
            out_dir,
            tile_span=tile_span,
            overlap_ratio=overlap_ratio,
            flip_y=flip_y,
        )
    # border_pad：把场景裁回真实世界并平移回 canonical 帧（margin 丢弃），
    # meta 的 world_voxel 同步回真实尺寸——后处理/渲染链路零感知。
    # 注意解码器局部帧以窗中心为零点：体素 V 的物理坐标 = (V − stride)·v2w，
    # 故真实世界 [pad, pad+real) 体素对应物理区间 [pad·v2w − ½tile_span, …)。
    if border_pad:
        from plyfile import PlyData as _PlyData, PlyElement as _PlyElement

        _ply = _PlyData.read(scene_ply)
        _v = _ply["vertex"].data.copy()
        _x = np.asarray(_v["x"], dtype=np.float64)
        _z = np.asarray(_v["z"], dtype=np.float64)
        _lo = pad_phys - 0.5 * float(tile_span)
        _hi_x = _lo + real_world[0] * float(voxel_to_world)
        _hi_z = _lo + real_world[1] * float(voxel_to_world)
        if flip_y:
            _keep = (_x >= _lo) & (_x < _hi_x) & (_z <= -_lo) & (_z > -_hi_z)
        else:
            _keep = (_x >= _lo) & (_x < _hi_x) & (_z >= _lo) & (_z < _hi_z)
        _v = _v[_keep]
        _v["x"] = (_x[_keep] - pad_phys).astype(_v["x"].dtype)
        _v["z"] = (
            (_z[_keep] + pad_phys) if flip_y else (_z[_keep] - pad_phys)
        ).astype(_v["z"].dtype)
        _PlyData([_PlyElement.describe(_v, "vertex")], text=False).write(scene_ply)
        _meta_p = os.path.splitext(scene_ply)[0] + "_meta.json"
        try:
            with open(_meta_p, encoding="utf-8") as _f:
                _meta = json.load(_f)
            _meta["world_voxel"] = list(real_world)
            _meta["num_gaussians"] = int(_keep.sum())
            _meta["border_pad"] = border_pad
            with open(_meta_p, "w", encoding="utf-8") as _f:
                json.dump(_meta, _f, indent=2)
        except OSError:
            pass
        print(
            f"[strict] border_pad 裁剪：{int(_keep.sum())}/{len(_keep)} 高斯保留，"
            f"场景回 canonical 帧 {real_world}"
        )

    # Stamp method tags onto scene meta for Lab / offline analysis.
    meta_path = os.path.splitext(scene_ply)[0] + "_meta.json"
    try:
        meta = {}
        if os.path.isfile(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        meta["cond_fusion"] = cond_fusion
        meta["window_update"] = window_update
        meta["decode_mode"] = decode_mode
        if filaments_cfg is not None:
            meta["slat_provenance"] = bool(
                ((filaments_cfg.get("geo") or {}).get("slat_provenance") or {}).get(
                    "enabled", False
                )
            )
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    except OSError as e:
        print(f"[strict] warn: could not stamp method meta: {e}")
    print(f"[strict] scene: {scene_ply}")
    return scene_ply
