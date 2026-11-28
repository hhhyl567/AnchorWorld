from __future__ import annotations

import numpy as np
import torch

from core.local_velocity_ot import (
    center_support_index,
    first_moment_velocity,
    hungarian_barycenter_with_stats,
    local_velocity_ot_fuse,
    neighborhood_offsets,
)


def test_offsets_3cube():
    off = neighborhood_offsets(1)
    assert off.shape == (27, 3)
    assert neighborhood_offsets(0).shape == (1, 3)


def test_radius_zero_matches_independent_blend():
    torch.manual_seed(0)
    k, c, n = 3, 4, 5
    vels = [torch.randn(c, n, n, n) for _ in range(k)]
    w = torch.rand(n, n, n, k)
    w = w / w.sum(-1, keepdim=True)
    fused, stats = local_velocity_ot_fuse(vels, w, radius=0)
    blend = sum(vels[i] * w[..., i] for i in range(k))
    assert torch.allclose(fused, blend, atol=1e-5)
    assert stats["mean_source_shift_vox"] == 0.0
    assert stats["non_identity_rate"] == 0.0
    assert stats["cross_label_frac"] == 0.0


def test_identical_fields_identity_and_zero_rates():
    torch.manual_seed(1)
    base = torch.randn(2, 4, 4, 4)
    vels = [base.clone() for _ in range(3)]
    w = torch.tensor([0.5, 0.3, 0.2]).view(1, 1, 1, 3).expand(4, 4, 4, 3).contiguous()
    fused, stats = local_velocity_ot_fuse(vels, w, radius=1, max_iter=4)
    assert stats["mean_source_shift_vox"] < 1e-8
    assert stats["non_identity_rate"] < 1e-12
    assert stats["cross_label_frac"] < 1e-12
    assert torch.allclose(fused, base, atol=1e-4)


def test_two_point_identity_vs_swap_and_inits():
    # slots j=0,1 with r=−1,+1 and scalar velocities as in the handbook.
    k0 = np.array([[-1.0, -10.0], [1.0, 10.0]])
    k1 = np.array([[-1.0, 10.0], [1.0, -10.0]])
    supports = np.stack([k0, k1], axis=0)
    w = np.array([0.5, 0.5])
    z_id = 0.5 * k0 + 0.5 * k1
    z_sw = np.stack([0.5 * k0[0] + 0.5 * k1[1], 0.5 * k0[1] + 0.5 * k1[0]])
    assert np.allclose(z_id[:, 1].mean(), z_sw[:, 1].mean())
    z_mean, perms_mean, _ = hungarian_barycenter_with_stats(
        supports, w, max_iter=6, init="mean"
    )
    assert all(np.array_equal(p, np.arange(2)) for p in perms_mean)
    assert np.allclose(z_mean, z_id)
    z_as, perms_as, _ = hungarian_barycenter_with_stats(
        supports, w, max_iter=6, init=0
    )
    # Either fixed point is acceptable; rates must match the last permutation.
    for p in perms_as:
        assert p.shape == (2,)
        assert set(p.tolist()) == {0, 1}
    nid = float(np.mean([float(np.mean(p != np.arange(2))) for p in perms_as]))
    src = []
    r = np.array([-1.0, 1.0])
    for p in perms_as:
        src.extend(np.abs(r[p] - r).tolist())
    if nid < 1e-12:
        assert np.mean(src) < 1e-12
        assert np.allclose(z_as, z_id)
    else:
        assert np.mean(src) > 0.0
    j_id = center_support_index(z_id, spatial_dim=1)
    j_sw = center_support_index(z_sw, spatial_dim=1)
    assert j_id == 0
    assert first_moment_velocity(z_id, 1)[0] == first_moment_velocity(z_sw, 1)[0]
    assert z_id[j_id, 1] != z_sw[j_sw, 1]


def test_manual_nonidentity_first_moment_vs_center():
    z = np.array([[0.0, 3.0], [2.0, -1.0], [-0.5, 8.0]])
    mean_u = first_moment_velocity(z, spatial_dim=1)
    assert np.allclose(mean_u, z[:, 1].mean())
    j = center_support_index(z, spatial_dim=1)
    assert j == 0
    assert z[j, 1] != mean_u[0]
