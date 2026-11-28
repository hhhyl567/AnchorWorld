"""Tests for :mod:`core.k_cond_sampler` — the K-target morphing kernel.

These tests validate the mathematical contract of ``inject_sampler_k_target``:

  pred_final = Σ w_i · pred_i               (weighted conditional forward)
  if in cfg_interval and cfg_strength > 0:
      pred_final = (1 + s) · pred_final − s · pred_neg

The tests use a stub sampler + stub model instead of the real TRELLIS pipeline,
so they run CPU-only. See ``conftest.py`` for the stub installation.
"""

from __future__ import annotations

import torch

from core.k_cond_sampler import (
    _normalize_weights,
    inject_sampler_k_target,
    stack_conds,
)


# --------------------------------------------------------------------------
# Test doubles
# --------------------------------------------------------------------------

class _LinearModel:
    """A deterministic 'flow model' whose output is a known linear function
    of ``cond``. Because it's linear, we can hand-compute the expected
    weighted sum and diff it against the K-cond sampler's output.
    """

    def __init__(self, weight: float = 1.0):
        self.weight = weight
        self.calls: list[dict] = []

    def __call__(self, x_t, t, cond, step_idx=None, **kwargs):
        # Record the call so tests can assert K forwards happened.
        self.calls.append({"t": t, "cond": cond.detach().clone(),
                            "step_idx": step_idx, "kwargs": dict(kwargs)})
        # Output shape matches x_t so it can slot into an Euler step.
        # Contribution = mean-over-cond channels, broadcast to x_t shape.
        c_mean = cond.mean(dim=(-1, -2), keepdim=False)  # [B]
        return x_t * self.weight + c_mean.view(-1, *([1] * (x_t.ndim - 1)))


class _StubSampler:
    """Mimics the FlowEulerGuidanceIntervalSampler MRO enough for our patch."""

    def __init__(self):
        # `_inference_model` gets overwritten by inject_sampler_k_target.
        self._inference_model = self._default_inference_model

    def _default_inference_model(self, model, x_t, t, cond, step_idx=None, **kwargs):
        return model(x_t, t, cond, step_idx, **kwargs)


class _StubPipeline:
    def __init__(self):
        self.sparse_structure_sampler = _StubSampler()
        self.slat_sampler = _StubSampler()


# --------------------------------------------------------------------------
# _normalize_weights
# --------------------------------------------------------------------------

def test_normalize_weights_sums_to_one():
    w = _normalize_weights([2.0, 1.0, 1.0])
    assert abs(sum(w) - 1.0) < 1e-9
    assert w == [0.5, 0.25, 0.25]


def test_normalize_weights_all_zero_falls_back_to_uniform():
    w = _normalize_weights([0.0, 0.0, 0.0, 0.0])
    assert w == [0.25, 0.25, 0.25, 0.25]


def test_normalize_weights_tiny_values_treated_as_zero():
    w = _normalize_weights([1e-10, 1e-10])
    assert w == [0.5, 0.5]


# --------------------------------------------------------------------------
# stack_conds
# --------------------------------------------------------------------------

def test_stack_conds_concatenates_along_batch_and_dedups_neg():
    cond_a = {"cond": torch.ones(1, 4, 3),
              "neg_cond": torch.full((1, 4, 3), -1.0)}
    cond_b = {"cond": torch.full((1, 4, 3), 2.0),
              "neg_cond": torch.full((1, 4, 3), -2.0)}
    merged = stack_conds([cond_a, cond_b])
    assert merged["cond"].shape == (2, 4, 3)
    assert merged["neg_cond"].shape == (1, 4, 3)
    # First slice is cond_a, second is cond_b.
    assert torch.allclose(merged["cond"][0], cond_a["cond"][0])
    assert torch.allclose(merged["cond"][1], cond_b["cond"][0])
    # neg_cond is taken from the first entry.
    assert torch.allclose(merged["neg_cond"], cond_a["neg_cond"])


# --------------------------------------------------------------------------
# Weighted blending contract
# --------------------------------------------------------------------------

def _run_patched(pipeline_attr: str, weights, cond, apply_cfg=False,
                  neg_cond=None, cfg_strength=0.0, cfg_interval=(0.0, 1.0),
                  t=0.5):
    """Enter the context manager and dispatch one _inference_model call.

    Returns ``(pred, model.calls)`` so tests can assert both the value and the
    forward-count.
    """
    pipe = _StubPipeline()
    model = _LinearModel(weight=0.7)
    x_t = torch.randn(1, 4, 3)
    with inject_sampler_k_target(pipe, pipeline_attr, weights, apply_cfg=apply_cfg):
        sampler = getattr(pipe, pipeline_attr)
        pred = sampler._inference_model(
            model, x_t, t, cond,
            step_idx=0, neg_cond=neg_cond,
            cfg_strength=cfg_strength, cfg_interval=cfg_interval,
        )
    return pred, model.calls, x_t


def test_k_target_K1_reduces_to_single_forward():
    cond = torch.ones(1, 4, 3)
    pred, calls, x_t = _run_patched("slat_sampler", [1.0], cond)
    assert len(calls) == 1
    # Linear model output: x_t * 0.7 + mean(cond) = x_t * 0.7 + 1.0
    expected = x_t * 0.7 + 1.0
    assert torch.allclose(pred, expected)


def test_k_target_K2_uniform_average():
    cond = torch.stack([torch.ones(4, 3), torch.full((4, 3), 3.0)])  # [2, 4, 3]
    pred, calls, x_t = _run_patched("slat_sampler", [0.5, 0.5], cond)
    # Two forward calls: cond=1 and cond=3
    assert len(calls) == 2
    # Weighted output: 0.5*(x*0.7 + 1.0) + 0.5*(x*0.7 + 3.0) = x*0.7 + 2.0
    expected = x_t * 0.7 + 2.0
    assert torch.allclose(pred, expected)


def test_k_target_K4_barycentric_center_tile():
    """Middle tile of a 3x3 grid: [0.25, 0.25, 0.25, 0.25]."""
    conds = torch.stack([torch.full((4, 3), float(v)) for v in (1, 2, 5, 10)])
    pred, calls, x_t = _run_patched("slat_sampler", [0.25] * 4, conds)
    assert len(calls) == 4
    # Weighted mean of cond values: (1+2+5+10)/4 = 4.5
    expected = x_t * 0.7 + 4.5
    assert torch.allclose(pred, expected)


def test_k_target_skips_near_zero_weights():
    """Weights below 1e-6 should skip the forward pass — saves compute."""
    conds = torch.stack([torch.ones(4, 3), torch.full((4, 3), 999.0),
                          torch.full((4, 3), 3.0)])
    pred, calls, x_t = _run_patched("slat_sampler", [0.5, 0.0, 0.5], conds)
    assert len(calls) == 2  # middle one skipped
    # Post-normalization the effective weights are still 0.5 / 0 / 0.5
    expected = x_t * 0.7 + (0.5 * 1.0 + 0.5 * 3.0)
    assert torch.allclose(pred, expected)


def test_k_target_weights_get_renormalized():
    """[2, 1, 1] should behave like [0.5, 0.25, 0.25]."""
    conds = torch.stack([torch.full((4, 3), float(v)) for v in (10, 4, 4)])
    pred, calls, x_t = _run_patched("slat_sampler", [2.0, 1.0, 1.0], conds)
    assert len(calls) == 3
    # Expected cond contribution: 0.5*10 + 0.25*4 + 0.25*4 = 7
    expected = x_t * 0.7 + 7.0
    assert torch.allclose(pred, expected)


# --------------------------------------------------------------------------
# CFG behavior
# --------------------------------------------------------------------------

def test_k_target_cfg_applied_when_in_interval():
    cond = torch.stack([torch.ones(4, 3), torch.full((4, 3), 3.0)])
    neg = torch.zeros(1, 4, 3)
    pred, calls, x_t = _run_patched(
        "slat_sampler", [0.5, 0.5], cond, apply_cfg=True,
        neg_cond=neg, cfg_strength=3.0, cfg_interval=(0.0, 1.0), t=0.5,
    )
    # K=2 cond forwards + 1 uncond forward = 3
    assert len(calls) == 3
    # weighted_pred = x*0.7 + 2.0, neg_pred = x*0.7 + 0
    # cfg = (1+3)*(x*0.7+2) - 3*(x*0.7) = 4x*0.7 + 8 - 3x*0.7 = x*0.7 + 8
    expected = x_t * 0.7 + 8.0
    assert torch.allclose(pred, expected)


def test_k_target_cfg_skipped_when_outside_interval():
    cond = torch.stack([torch.ones(4, 3), torch.full((4, 3), 3.0)])
    neg = torch.zeros(1, 4, 3)
    pred, calls, x_t = _run_patched(
        "slat_sampler", [0.5, 0.5], cond, apply_cfg=True,
        neg_cond=neg, cfg_strength=3.0, cfg_interval=(0.9, 1.0), t=0.1,
    )
    # Interval excludes t=0.1 → no uncond forward
    assert len(calls) == 2
    expected = x_t * 0.7 + 2.0  # no CFG applied
    assert torch.allclose(pred, expected)


def test_k_target_cfg_skipped_when_apply_cfg_false():
    cond = torch.stack([torch.ones(4, 3), torch.full((4, 3), 3.0)])
    neg = torch.zeros(1, 4, 3)
    pred, calls, x_t = _run_patched(
        "slat_sampler", [0.5, 0.5], cond, apply_cfg=False,
        neg_cond=neg, cfg_strength=3.0,
    )
    assert len(calls) == 2  # no uncond forward
    expected = x_t * 0.7 + 2.0
    assert torch.allclose(pred, expected)


# --------------------------------------------------------------------------
# Restore behavior
# --------------------------------------------------------------------------

def test_context_manager_restores_inference_method():
    pipe = _StubPipeline()
    sampler = pipe.slat_sampler
    original = sampler._inference_model
    with inject_sampler_k_target(pipe, "slat_sampler", [1.0]):
        assert sampler._inference_model is not original
    # After exit, must be restored (identity check on bound method target).
    assert sampler._inference_model is original


def test_context_manager_restores_even_on_exception():
    pipe = _StubPipeline()
    sampler = pipe.slat_sampler
    original = sampler._inference_model
    try:
        with inject_sampler_k_target(pipe, "slat_sampler", [1.0]):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert sampler._inference_model is original


# --------------------------------------------------------------------------
# Assertion: cond batch must equal K
# --------------------------------------------------------------------------

def test_k_target_asserts_batch_size_matches_K():
    """If caller stacks 3 conds but requests K=2, we should assert loudly."""
    import pytest

    pipe = _StubPipeline()
    conds = torch.stack([torch.ones(4, 3) for _ in range(3)])  # K=3
    with inject_sampler_k_target(pipe, "slat_sampler", [0.5, 0.5]):  # K=2
        with pytest.raises(AssertionError):
            pipe.slat_sampler._inference_model(
                _LinearModel(), torch.randn(1, 4, 3), 0.5, conds,
            )
