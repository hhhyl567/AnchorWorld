from __future__ import annotations

import numpy as np

from core.residual_field_ot import (
    apply_cfg,
    assignment_objective,
    center_slot_index,
    fixed_support_barycenter,
    identity_perms,
    neighborhood_offsets,
    source_shifts,
)


def test_radius_zero_matches_blend_and_cfg():
    feats = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])  # K=2,M=1,C=2
    w = np.array([0.25, 0.75])
    off = np.array([[0.0]])
    out = fixed_support_barycenter(feats, w, off, beta=1.0, ell=1.0, scale=1.0, max_iter=3)
    blend = 0.25 * feats[0, 0] + 0.75 * feats[1, 0]
    assert np.allclose(out["u_center"], blend)
    assert all(np.array_equal(p, np.array([0])) for p in out["perms"])
    v0 = np.array([0.5, -1.0])
    cfg_b = apply_cfg(blend, v0, 7.5, True)
    cfg_o = apply_cfg(out["u_center"], v0, 7.5, True)
    assert np.allclose(cfg_b, cfg_o)


def test_identical_fields_identity_rates():
    off = neighborhood_offsets(1, dim=3)
    m = off.shape[0]
    base = np.random.default_rng(0).normal(size=(m, 4))
    feats = np.stack([base, base, base], axis=0)
    w = np.array([0.5, 0.3, 0.2])
    out = fixed_support_barycenter(feats, w, off, beta=1.0, ell=1.0, scale=1.0, max_iter=6)
    assert np.allclose(out["u"], base)
    for p in out["perms"]:
        assert np.array_equal(p, np.arange(m))
        assert float(source_shifts(off, p).mean()) == 0.0


def test_two_point_identity_vs_swap_objectives():
    a = 4.0
    s = 2.0
    beta = 1.0
    ell = 2.0
    off = np.array([[-1.0], [1.0]])
    d1 = np.array([[-a], [a]])
    d2 = np.array([[a], [-a]])
    feats = np.stack([d1, d2], axis=0)
    w = np.array([0.5, 0.5])
    u_id = np.zeros((2, 1))
    p_id = identity_perms(2, 2)
    obj_id = assignment_objective(feats, w, off, u_id, p_id, beta=beta, ell=ell, scale=s)
    assert np.allclose(obj_id, (a / s) ** 2)
    p_sw = [np.array([0, 1]), np.array([1, 0])]
    u_sw = np.array([[-a], [a]])
    obj_sw = assignment_objective(feats, w, off, u_sw, p_sw, beta=beta, ell=ell, scale=s)
    assert np.allclose(obj_sw, beta / 2.0)
    mean = fixed_support_barycenter(
        feats, w, off, beta=beta, ell=ell, scale=s, max_iter=8, init="mean"
    )
    asym = fixed_support_barycenter(
        feats, w, off, beta=0.1, ell=ell, scale=s, max_iter=8, init=0
    )
    assert all(np.array_equal(p, np.arange(2)) for p in mean["perms"])
    assert any(not np.array_equal(p, np.arange(2)) for p in asym["perms"])
    assert np.allclose(mean["u"], u_id)


def test_first_moment_not_center():
    off = np.array([[0.0], [1.0], [-1.0]])
    u = np.array([[3.0], [-1.0], [8.0]])
    j0 = center_slot_index(off)
    assert j0 == 0
    assert float(u[j0, 0]) != float(u.mean())


def test_constant_shift_invariance():
    rng = np.random.default_rng(2)
    off = neighborhood_offsets(1, dim=1)
    m = off.shape[0]
    feats = rng.normal(size=(2, m, 3))
    w = np.array([0.4, 0.6])
    c = np.array([1.5, -2.0, 0.25])
    a = fixed_support_barycenter(feats, w, off, beta=1.0, ell=1.0, scale=2.0, max_iter=8, init="mean")
    b = fixed_support_barycenter(
        feats + c[None, None, :], w, off, beta=1.0, ell=1.0, scale=2.0, max_iter=8, init="mean"
    )
    for p, q in zip(a["perms"], b["perms"]):
        assert np.array_equal(p, q)
    assert np.allclose(b["u_center"], a["u_center"] + c)


def test_objective_nonincreasing_and_finite():
    rng = np.random.default_rng(3)
    off = neighborhood_offsets(1, dim=1)
    feats = rng.normal(size=(3, off.shape[0], 2))
    w = np.array([0.2, 0.3, 0.5])
    out = fixed_support_barycenter(feats, w, off, beta=0.25, ell=1.0, scale=1.0, max_iter=8)
    hist = np.asarray(out["obj_hist"])
    assert np.isfinite(hist).all()
    assert not out["nan"]
    diffs = np.diff(hist)
    assert np.all(diffs <= 1e-8)
    assert out["obj_final"] <= out["obj_identity"] + 1e-8
    m = off.shape[0]
    for p in out["perms"]:
        assert sorted(p.tolist()) == list(range(m))
