"""Check that diagnostic controls isolate weighting and token matching."""
import numpy as np
import torch

from core.anchorworld.anchor_weights import window_center_weight_field
from core.anchorworld.window_morph import build_window_plan
from core.ot_cond_fusion import precompute_window_ot_conds


def test_center_fields_match_ot_weights_for_dense_and_sparse_points():
    _, windows = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    anchors = [[32, 32], [160, 32], [32, 160], [160, 160]]
    # Constant, distinct features let OT expose the exact mixture weights.
    conds = torch.eye(4)[:, None, :].repeat(1, 3, 1)
    ot = precompute_window_ot_conds(conds, windows, anchors, 80,
                                    one_hot_at_anchors=False)
    for win, ctx in zip(windows, ot):
        for shape in [(2, 2, 2), (7,)]:
            weights = window_center_weight_field(win, shape, anchors, 80)
            assert np.allclose(weights, ctx[0, 0].numpy(), atol=1e-7)
            assert np.allclose(weights.sum(-1), 1)
        scaled = window_center_weight_field(win, (1,), np.array(anchors)*.5,
                                            40, voxel_to_world=.5)
        assert np.allclose(scaled[0], ctx[0, 0].numpy(), atol=1e-7)


def test_linear_does_not_perform_ot_matching_or_consume_rng(monkeypatch):
    _, windows = build_window_plan(1, 1, window_size=64, overlap_ratio=.5)
    cx, cy = windows[0].center[:2]
    anchors = [[cx-32, cy], [cx+32, cy]]
    # Same distributions but opposite token order: OT preserves the two modes,
    # whereas index-wise interpolation collapses them to their midpoint.
    conds = torch.tensor([[[0.], [10.]], [[10.], [0.]]])
    from core import ot_cond_fusion as module
    from core.spatial_ot_barycenter import solve_spatial_barycenters
    expected, _ = solve_spatial_barycenters(
        conds.numpy(), [[.5, .5]], [], strength=0,
        init=np.array([[[0.], [10.]]]))
    assert np.allclose(np.sort(expected[0, :, 0]), [0, 10])

    def forbidden(*args, **kwargs):
        raise AssertionError("linear control must not invoke OT")
    monkeypatch.setattr(module, "fuse_cond_ot", forbidden)
    state = torch.random.get_rng_state().clone()
    linear = precompute_window_ot_conds(conds, windows, anchors, 80,
        one_hot_at_anchors=False, token_linear=True)
    assert torch.equal(linear[0], torch.tensor([[[5.], [5.]]]))
    assert torch.equal(state, torch.random.get_rng_state())
