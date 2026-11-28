"""Spatial K-cond sampler injection for AnchorWorld Eq.4.

When weights are constant across a window (``center`` mode), behaviour matches
``core.k_cond_sampler.inject_sampler_k_target``. When a SparseTensor carries
per-voxel planar weights (``spatial`` mode), feats are fused as
``Σ_k w_k(x_i) · pred_k.feats[i]``.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Sequence

import numpy as np

from core import _env  # noqa: F401
from core.k_cond_sampler import stack_conds

from .anchor_weights import anchor_gaussian_weights, planar_anchor_weight_field, voxel_planar_coords


@contextmanager
def inject_sampler_spatial_k_target(
    pipeline,
    sampler_name: str,
    weights: Sequence[float] | np.ndarray,
    *,
    apply_cfg: bool = True,
    weight_provider=None,
) -> Iterator[None]:
    from trellis.pipelines.samplers import FlowEulerSampler

    sampler = getattr(pipeline, sampler_name)
    old_infer = sampler._inference_model
    static_w = np.asarray(weights, dtype=np.float64).reshape(-1)
    s = float(static_w.sum())
    if s <= 1e-8:
        static_w = np.full_like(static_w, 1.0 / max(len(static_w), 1))
    else:
        static_w = static_w / s

    def _new_inference_model(
        self,
        model,
        x_t,
        t,
        cond,
        step_idx=None,
        neg_cond=None,
        cfg_strength: float = 0.0,
        cfg_interval=(0.0, 1.0),
        **kwargs,
    ):
        import torch

        K = int(cond.shape[0])
        w_mat = None
        if weight_provider is not None:
            raw = weight_provider(x_t)
            raw = np.asarray(raw, dtype=np.float64)
            if raw.ndim == 1:
                w_vec = raw / max(raw.sum(), 1e-8)
            elif raw.ndim == 2:
                if raw.shape[1] != K:
                    raise ValueError(f"provider K={raw.shape[1]} != {K}")
                # normalize rows
                row = raw.sum(axis=1, keepdims=True)
                raw = raw / np.maximum(row, 1e-8)
                # constant rows → scalar path
                if np.allclose(raw, raw[0:1], atol=1e-6):
                    w_vec = raw[0]
                else:
                    w_mat = raw
                    w_vec = None
            else:
                raise ValueError(f"bad provider shape {raw.shape}")
        else:
            if len(static_w) != K:
                raise ValueError(f"weights K={len(static_w)} != cond K={K}")
            w_vec = static_w

        # --- scalar (center) path ---
        if w_mat is None:
            assert w_vec is not None
            pred = None
            for i, wi in enumerate(w_vec):
                if float(wi) < 1e-6:
                    continue
                pi = FlowEulerSampler._inference_model(
                    self, model, x_t, t, cond[i : i + 1], step_idx, **kwargs
                )
                pred = pi * float(wi) if pred is None else pred + pi * float(wi)
        else:
            # --- spatial SparseTensor path ---
            preds = []
            for i in range(K):
                if float(w_mat[:, i].max()) < 1e-6:
                    preds.append(None)
                    continue
                pi = FlowEulerSampler._inference_model(
                    self, model, x_t, t, cond[i : i + 1], step_idx, **kwargs
                )
                preds.append(pi)
            real = next(p for p in preds if p is not None)
            if not hasattr(real, "feats"):
                # Dense spatial not fully supported → fall back to mean spatial weight
                w_vec = w_mat.mean(axis=0)
                w_vec = w_vec / max(w_vec.sum(), 1e-8)
                pred = None
                for i, wi in enumerate(w_vec):
                    if preds[i] is None:
                        continue
                    pred = preds[i] * float(wi) if pred is None else pred + preds[i] * float(wi)
            else:
                acc = torch.zeros_like(real.feats)
                for i, pi in enumerate(preds):
                    if pi is None:
                        continue
                    wi = torch.as_tensor(
                        w_mat[:, i], device=pi.feats.device, dtype=pi.feats.dtype
                    ).unsqueeze(-1)
                    acc = acc + pi.feats * wi
                pred = real.replace(acc)

        if apply_cfg and neg_cond is not None and cfg_strength > 0:
            if cfg_interval[0] <= t <= cfg_interval[1]:
                neg_pred = FlowEulerSampler._inference_model(
                    self, model, x_t, t, neg_cond, step_idx, **kwargs
                )
                if hasattr(pred, "feats"):
                    pred = pred.replace(
                        (1 + cfg_strength) * pred.feats - cfg_strength * neg_pred.feats
                    )
                else:
                    pred = (1 + cfg_strength) * pred - cfg_strength * neg_pred
        return pred

    sampler._inference_model = _new_inference_model.__get__(sampler, type(sampler))
    try:
        yield
    finally:
        sampler._inference_model = old_infer


def make_window_weight_provider(
    window,
    anchors_planar: Sequence[Sequence[float]],
    sigma: float,
    *,
    world_origin: Sequence[float] = (0.0, 0.0, 0.0),
    voxel_to_world: float = 1.0,
    planar_axes: tuple[int, int] = (0, 1),
    mode: str = "center",
):
    """weight_provider(x_t) -> [K] or [N, K]."""
    anchors = np.asarray(anchors_planar, dtype=np.float64).reshape(-1, 2)
    center_planar = [
        window.center[planar_axes[0]] * voxel_to_world,
        window.center[planar_axes[1]] * voxel_to_world,
    ]
    center_w = anchor_gaussian_weights(center_planar, anchors, sigma=sigma)

    def provider(x_t):
        if mode != "spatial":
            return center_w.copy()

        if hasattr(x_t, "coords"):
            c = x_t.coords[:, 1:4].detach().cpu().numpy().astype(np.float64)
            c_world = c + np.asarray(window.origin, dtype=np.float64)[None, :]
            planar = voxel_planar_coords(
                c_world,
                world_origin=world_origin,
                voxel_to_world=voxel_to_world,
                planar_axes=planar_axes,
            )
            return planar_anchor_weight_field(planar, anchors, sigma=sigma)

        # Dense volume: use window-center weights (spatial dense fusion is lossy)
        return center_w.copy()

    return provider


__all__ = [
    "stack_conds",
    "inject_sampler_spatial_k_target",
    "make_window_weight_provider",
]
