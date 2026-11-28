import numpy as np
import pytest
from core.spatial_ot_barycenter import solve_spatial_barycenters
from core.ot_cond_fusion import free_support_w2_barycenter


def test_single_token_matches_graph_laplacian_solution():
    x = np.array([[[0.]], [[10.]]])
    w = np.array([[1., 0.], [0., 1.]])
    z, report = solve_spatial_barycenters(x, w, [(0, 1)], strength=1)
    np.testing.assert_allclose(z[:, 0, 0], [10/3, 20/3])
    assert report['converged']


def test_zero_strength_matches_independent_and_objective_descends():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(3, 7, 4))
    w = rng.dirichlet(np.ones(3), size=4)
    edges = [(0, 1), (1, 2), (2, 3)]
    z, _ = solve_spatial_barycenters(x, w, edges, strength=0, max_iter=50)
    ref = np.stack([free_support_w2_barycenter(x, ww, method='hungarian', max_iter=50, tol=1e-6) for ww in w])
    np.testing.assert_allclose(z, ref, atol=1e-6)
    _, r = solve_spatial_barycenters(x, w, edges, strength=.3)
    assert np.all(np.diff([t['total'] for t in r['trace']]) <= 1e-9)


def test_window_reordering_equivariance():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(3, 6, 4))
    w = rng.dirichlet(np.ones(3), size=4)
    edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    z, _ = solve_spatial_barycenters(x, w, edges)
    order = np.array([3, 1, 0, 2])
    inv = np.argsort(order)
    remapped = [(inv[a], inv[b]) for a, b in edges]
    other, _ = solve_spatial_barycenters(x, w[order], remapped)
    np.testing.assert_allclose(z, other[inv], atol=1e-6)


def test_invalid_graph_rejected():
    with pytest.raises(ValueError):
        solve_spatial_barycenters(np.zeros((1, 2, 3)), np.ones((2, 1)), [(0, 1), (1, 0)])


def test_window_adapter_persists_graph_and_preserves_tensor_contract(tmp_path):
    import json
    import torch
    from core.ot_cond_fusion import precompute_window_ot_conds
    from core.anchorworld.window_morph import build_window_plan
    _, wins = build_window_plan(2, 2, window_size=64, overlap_ratio=.5)
    conds = torch.tensor(np.random.default_rng(9).normal(size=(2, 6, 4)), dtype=torch.float32)
    report_path = tmp_path / 'diag.json'
    common = dict(conds_ktc=conds, windows=wins,
                  anchors_planar=[wins[0].center[:2], wins[-1].center[:2]],
                  sigma_planar=64., one_hot_at_anchors=False)
    result = precompute_window_ot_conds(**common, spatial={
        'strength':.25, 'diagnostics_path':str(report_path)})
    assert len(result) == 4
    assert all(c.shape == (1, 6, 4) and c.dtype == conds.dtype for c in result)
    report = json.loads(report_path.read_text())
    assert report['edges'] == 4
    assert report['trace'][-1]['total'] <= report['trace'][0]['total']
    zero = precompute_window_ot_conds(**common, spatial={'strength':0, 'max_iter':50})
    old = precompute_window_ot_conds(**common, ot_kwargs={'max_iter':50})
    for a, b in zip(zero, old):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
