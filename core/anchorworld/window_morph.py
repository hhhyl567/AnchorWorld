"""Per-window AnchorWorld morphing (Eq.2 window role + Eq.4 anchor fusion).

Each overlapping 64³ window is generated with continuous planar-anchor
velocity fusion. Overlap stitching uses the shared 3D Gaussian kernel W
when merging decoded Gaussians into the world.
"""

from __future__ import annotations

import json
import os
from typing import Any, Sequence

import numpy as np

from core import _env  # noqa: F401
from core.k_cond_sampler import stack_conds
from core.weight_schedules import normalize_and_prune

from .anchor_weights import anchor_gaussian_weights
from .spatial_sampler import inject_sampler_spatial_k_target, make_window_weight_provider
from .window_grid import WindowSpec, build_overlapping_windows, world_size_for_grid


def run_window_morphing(
    pipeline: Any,
    window: WindowSpec,
    anchor_caches: dict,
    anchor_ids: list[str],
    anchors_planar: Sequence[Sequence[float]],
    sigma: float,
    morphing_params: dict,
    seed: int,
    save_path: str,
    *,
    weight_mode: str = "spatial",
    voxel_to_world: float = 1.0,
    planar_axes: tuple[int, int] = (0, 1),
    prune_threshold: float = 1e-3,
    formats: tuple = ("gaussian",),
) -> dict:
    """Generate one overlapping window under continuous anchor guidance."""
    import torch

    os.makedirs(save_path, exist_ok=True)
    device = pipeline.device

    # Center weight for pruning / logging
    center_planar = [
        window.center[planar_axes[0]] * voxel_to_world,
        window.center[planar_axes[1]] * voxel_to_world,
    ]
    # anchors_planar already in world units
    w_center = anchor_gaussian_weights(center_planar, anchors_planar, sigma=sigma)

    # Optional: force one-hot when this window sits on an anchor lattice cell
    # (paper: near an anchor, condition should dominate).
    one_hot_at_anchors = bool(morphing_params.get("one_hot_at_anchors", True))
    if one_hot_at_anchors:
        for i, a in enumerate(anchors_planar):
            if abs(center_planar[0] - a[0]) < 1e-3 and abs(center_planar[1] - a[1]) < 1e-3:
                w_center = np.zeros_like(w_center)
                w_center[i] = 1.0
                break

    idx, w_keep = normalize_and_prune(w_center.tolist(), threshold=prune_threshold)
    active_ids = [anchor_ids[i] for i in idx]
    active_anchors = [anchors_planar[i] for i in idx]

    cond_dicts = []
    for aid in active_ids:
        c = anchor_caches[aid]["cond"]
        cond_dicts.append(
            {"cond": c["cond"].to(device), "neg_cond": c["neg_cond"].to(device)}
        )
    merged_cond = stack_conds(cond_dicts)

    provider = make_window_weight_provider(
        window,
        active_anchors,
        sigma=sigma,
        voxel_to_world=voxel_to_world,
        planar_axes=planar_axes,
        mode=weight_mode,
    )

    ss_steps = int(morphing_params.get("sparse_structure_steps", 25))
    slat_steps = int(morphing_params.get("slat_steps", 25))
    cfg_strength = float(morphing_params.get("cfg_strength", 3.5))
    ss_params = {"steps": ss_steps, "cfg_strength": cfg_strength}
    slat_params = {"steps": slat_steps, "cfg_strength": cfg_strength}

    import gc

    def _flush():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    torch.manual_seed(seed)
    _flush()
    with inject_sampler_spatial_k_target(
        pipeline,
        "sparse_structure_sampler",
        w_keep,
        weight_provider=provider,
    ):
        coords = pipeline.sample_sparse_structure(
            merged_cond, num_samples=1, sampler_params=ss_params
        )

    _flush()
    with inject_sampler_spatial_k_target(
        pipeline,
        "slat_sampler",
        w_keep,
        weight_provider=provider,
    ):
        slat = pipeline.sample_slat(merged_cond, coords, slat_params)

    del merged_cond, cond_dicts
    _flush()

    outputs: dict = {}
    if formats:
        outputs = pipeline.decode_slat(slat, list(formats))
        if "gaussian" in outputs:
            g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
            g.save_ply(os.path.join(save_path, "mesh.ply"))
            # Drop heavy GPU tensors; caller only needs paths for fusion.
            try:
                outputs["gaussian"] = None
                del g
            except Exception:
                pass

    # Release SLAT / coords from this window (kept on CPU refs only if needed)
    try:
        del slat
    except Exception:
        pass
    try:
        del coords
    except Exception:
        pass
    _flush()

    meta = {
        "window_index": window.index,
        "origin": list(window.origin),
        "center": list(window.center),
        "grid_index": list(window.grid_index),
        "active_ids": active_ids,
        "center_weights": {aid: float(w) for aid, w in zip(active_ids, w_keep)},
        "weight_mode": weight_mode,
        "sigma": sigma,
    }
    with open(os.path.join(save_path, "window_info.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return {
        "gaussian": None,
        "slat": None,
        "coords": None,
        "save_path": save_path,
        "meta": meta,
        "window": window,
    }


def build_window_plan(
    grid_w: int,
    grid_h: int,
    *,
    window_size: int = 64,
    overlap_ratio: float = 0.5,
) -> tuple[tuple[int, int, int], list[WindowSpec]]:
    """Create world voxel size + overlapping windows for a W×H window lattice."""
    world = world_size_for_grid(grid_w, grid_h, window_size=window_size, overlap_ratio=overlap_ratio)
    windows = build_overlapping_windows(world, window_size=window_size, overlap_ratio=overlap_ratio)
    return world, windows


def anchors_to_planar_world(
    anchor_positions: dict[str, tuple[float, float]],
    *,
    window_size: int = 64,
    overlap_ratio: float = 0.5,
    voxel_to_world: float = 1.0,
) -> tuple[list[str], list[tuple[float, float]]]:
    """Map grid (ix, iy) anchor positions to planar voxel coords at window centers.

    Anchor ``position`` uses the same lattice as window grid_index (ix, iy) on
    the voxel ground plane (x, y); voxel z is vertical.
    """
    stride = max(1, int(round(window_size * (1.0 - overlap_ratio))))
    half = (window_size - 1) * 0.5
    ids = list(anchor_positions.keys())
    planar = []
    for aid in ids:
        ix, iy = anchor_positions[aid]
        cx = float(ix) * stride + half
        cy = float(iy) * stride + half
        planar.append((cx * voxel_to_world, cy * voxel_to_world))
    return ids, planar
