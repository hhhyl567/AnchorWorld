import pytest
import torch
from core.condition_norm_restore import restore_condition_norm


def test_radial_restore_and_single_anchor():
    a = torch.tensor([[[3., 0.], [0., 4.]], [[0., 3.], [4., 0.]]])
    z = a.mean(0, keepdim=True)
    out = restore_condition_norm(z, a, [.5, .5])
    assert torch.allclose(out.norm(dim=-1), torch.tensor([[3., 4.]]))
    assert torch.allclose(torch.nn.functional.normalize(out, dim=-1), torch.nn.functional.normalize(z, dim=-1))
    assert torch.equal(restore_condition_norm(a[:1], a, [1., 0.]), a[:1])


def test_zero_and_invalid_weights():
    a = torch.ones(2, 3, 4)
    assert torch.equal(restore_condition_norm(torch.zeros(1,3,4), a, [.5,.5]), torch.zeros(1,3,4))
    with pytest.raises(ValueError):
        restore_condition_norm(a[:1], a, [-1.,2.])


def test_condition_locality_units_and_norm_target():
    import numpy as np
    from core.anchorworld.anchor_weights import anchor_gaussian_weights
    scale = 1 / 64
    anchors = np.array([[32,32],[160,32],[32,160],[160,160]])
    for cp in ([32,32], [64,96], [96,96]):
        w = anchor_gaussian_weights(cp, anchors, 80)
        local = anchor_gaussian_weights(np.array(cp)*scale, anchors*scale, 80/np.sqrt(2)*scale)
        np.testing.assert_allclose(local, w*w/(w*w).sum(), atol=1e-12)
    # Different source norms: verify weighted squared norm, not average length.
    a = torch.tensor([[[3.,0.]], [[0.,4.]]])
    out = restore_condition_norm(torch.tensor([[[1.,1.]]]), a, [.5,.5])
    assert torch.allclose(out.square().sum(-1), torch.tensor([[12.5]]))
