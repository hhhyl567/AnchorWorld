"""Unit tests for AnchorWorld math (Eq.2–4), no GPU."""

from __future__ import annotations

import numpy as np
import pytest

from core.anchorworld.anchor_weights import (
    anchor_gaussian_weights,
    anchor_index_for_window,
    one_hot_anchor_field,
    planar_anchor_weight_field,
    voxel_planar_coords,
)
from core.anchorworld.latent_fusion import (
    euler_step,
    fuse_sparse_preds,
    fuse_window_velocities,
    gaussian_window_kernel_3d,
)
from core.anchorworld.overlap_blend import simulate_dense_multidiffusion_step
from core.anchorworld.window_grid import (
    build_overlapping_windows,
    covering_windows,
    world_size_for_grid,
)
from core.anchorworld.window_morph import anchors_to_planar_world, build_window_plan


def test_window_half_overlap_1d():
    world = world_size_for_grid(2, 1, window_size=64, overlap_ratio=0.5)
    assert world == (96, 64, 64)
    wins = build_overlapping_windows(world, window_size=64, overlap_ratio=0.5)
    assert len(wins) == 2
    assert wins[0].origin == (0, 0, 0)
    assert wins[1].origin == (32, 0, 0)
    # midpoint of overlap covered by both
    mid = (48, 32, 32)
    cov = covering_windows(wins, mid)
    assert len(cov) == 2


def test_build_window_plan_2x2():
    # Lattice tiles the voxel ground plane (x, y); voxel z (vertical) stays 64.
    world, wins = build_window_plan(2, 2, window_size=64, overlap_ratio=0.5)
    assert world == (96, 96, 64)
    assert len(wins) == 4
    origins = {w.grid_index: w.origin for w in wins}
    assert origins[(0, 0, 0)] == (0, 0, 0)
    assert origins[(1, 0, 0)] == (32, 0, 0)
    assert origins[(0, 1, 0)] == (0, 32, 0)
    assert origins[(1, 1, 0)] == (32, 32, 0)


def test_gaussian_kernel_peaks_at_center():
    k = gaussian_window_kernel_3d(16, sigma=4.0)
    assert k.shape == (16, 16, 16)
    c = 7  # (16-1)/2 floored index ~7.5 → check near center max
    assert k[8, 8, 8] == pytest.approx(k.max(), rel=0, abs=1e-5)
    assert k[0, 0, 0] < k[8, 8, 8]


def test_fuse_window_velocities_uniform():
    wins = build_overlapping_windows((96, 64, 64), 64, 0.5)
    assert len(wins) == 2
    preds = [np.ones((64, 64, 64), dtype=np.float32) * (i + 1) for i in range(2)]
    fused = fuse_window_velocities((96, 64, 64), wins, preds)
    # Non-overlap left region dominated by window0 (=1)
    assert fused[8, 32, 32] == pytest.approx(1.0, abs=1e-3)
    # Non-overlap right dominated by window1 (=2)
    assert fused[88, 32, 32] == pytest.approx(2.0, abs=1e-3)
    # Overlap blend between 1 and 2
    mid = fused[48, 32, 32]
    assert 1.0 < mid < 2.0


def test_euler_step():
    s = np.ones((4, 4, 4), dtype=np.float32)
    v = np.full((4, 4, 4), 2.0, dtype=np.float32)
    out = euler_step(s, v, dt=0.25)
    assert out[0, 0, 0] == pytest.approx(0.5)


def test_anchor_weights_one_hot_at_anchor():
    w = anchor_gaussian_weights((0.0, 0.0), [(0.0, 0.0), (10.0, 10.0)], sigma=1.0)
    assert w[0] > 0.99
    assert abs(w.sum() - 1.0) < 1e-9


def test_anchor_weights_midpoint_equal():
    w = anchor_gaussian_weights((5.0, 5.0), [(0.0, 0.0), (10.0, 10.0)], sigma=5.0)
    assert abs(w[0] - w[1]) < 1e-6
    assert abs(w.sum() - 1.0) < 1e-9


def test_planar_field_shape():
    grid = np.stack(
        np.meshgrid(np.linspace(0, 2, 5), np.linspace(0, 2, 4), indexing="ij"),
        axis=-1,
    )
    w = planar_anchor_weight_field(grid, [(0, 0), (2, 2)], sigma=1.0)
    assert w.shape == (5, 4, 2)
    assert np.allclose(w.sum(axis=-1), 1.0)


def test_fuse_sparse_preds():
    preds = [np.ones((10, 3)) * 1.0, np.ones((10, 3)) * 3.0]
    weights = np.zeros((10, 2))
    weights[:, 0] = 0.25
    weights[:, 1] = 0.75
    out = fuse_sparse_preds(np.zeros((10, 3)), preds, weights)
    assert out.shape == (10, 3)
    assert out[0, 0] == pytest.approx(0.25 * 1 + 0.75 * 3)


def test_anchors_to_planar_world():
    ids, planar = anchors_to_planar_world(
        {"a": (0, 0), "b": (1, 0), "c": (0, 2)},
        window_size=64,
        overlap_ratio=0.5,
        voxel_to_world=1.0,
    )
    assert ids == ["a", "b", "c"]
    # first grid axis → voxel x
    assert planar[0][0] == pytest.approx(31.5)
    assert planar[1][0] == pytest.approx(32 + 31.5)
    # second grid axis → voxel y (stride 32 per lattice step)
    assert planar[2][1] == pytest.approx(64 + 31.5)


def test_simulate_multidiffusion_toy():
    world = (32, 16, 16)
    wins = build_overlapping_windows(world, window_size=16, overlap_ratio=0.5)
    rng = np.random.default_rng(0)
    latent = rng.normal(size=world).astype(np.float32)

    def model_fn(crop, win):
        # pretend velocity = constant identity toward zero
        return crop * 0.5

    nxt = simulate_dense_multidiffusion_step(latent, model_fn, wins, dt=0.5)
    assert nxt.shape == latent.shape
    # |latent| should shrink on average
    assert np.mean(np.abs(nxt)) < np.mean(np.abs(latent))


def test_voxel_planar_coords():
    coords = np.array([[0, 0, 0], [10, 5, 20]], dtype=np.float64)
    p = voxel_planar_coords(coords, voxel_to_world=0.5, planar_axes=(0, 1))
    assert p.shape == (2, 2)
    assert p[1, 0] == pytest.approx(5.0)
    assert p[1, 1] == pytest.approx(2.5)
    # default planar axes are the voxel ground plane (x, y)
    p_default = voxel_planar_coords(coords, voxel_to_world=0.5)
    assert np.allclose(p_default, p)


def test_anchor_index_for_window_1x6():
    world, wins = build_window_plan(6, 1, window_size=64, overlap_ratio=0.5)
    assert len(wins) == 6
    pos = {"volcano": (0, 0), "snow": (5, 0)}
    assert anchor_index_for_window(wins[0], ["volcano", "snow"], pos) == 0
    assert anchor_index_for_window(wins[5], ["volcano", "snow"], pos) == 1
    assert anchor_index_for_window(wins[3], ["volcano", "snow"], pos) is None


def test_one_hot_anchor_field():
    w = one_hot_anchor_field((4, 4), 3, 1)
    assert w.shape == (4, 4, 3)
    assert np.allclose(w.sum(axis=-1), 1.0)
    assert np.all(w[..., 0] == 0.0)
    assert np.all(w[..., 1] == 1.0)
    assert np.all(w[..., 2] == 0.0)


def test_ss_window_slices_align():
    from core.anchorworld.world_multidiffusion import _ss_scale, _window_ss_slices

    world, wins = build_window_plan(3, 3, window_size=64, overlap_ratio=0.5)
    assert world == (128, 128, 64)
    assert len(wins) == 9
    scale = _ss_scale(64, 16)
    assert scale == 4
    # corner and center windows map to exact 16³ crops on 32×32×16 SS grid
    for win in wins:
        sx, sy, sz = _window_ss_slices(win, scale)
        assert sx.stop - sx.start == 16
        assert sy.stop - sy.start == 16
        assert sz.stop - sz.start == 16
        assert sx.start % 1 == 0
    # 3×3 half-overlap on (x, y): SS world 32×32×16, stride 8 → origins 0,8,16
    xs = sorted({_window_ss_slices(w, scale)[0].start for w in wins})
    ys = sorted({_window_ss_slices(w, scale)[1].start for w in wins})
    zs = sorted({_window_ss_slices(w, scale)[2].start for w in wins})
    assert xs == [0, 8, 16]
    assert ys == [0, 8, 16]
    assert zs == [0]  # single vertical layer


def test_soft_voronoi_overlap_is_partition_of_unity_at_four_way_junction():
    from core.anchorworld.world_multidiffusion import _soft_voronoi_planar_weights

    # 2x2 lattice on the voxel (x,y) plane; PLY centers are (ix*0.5, -iy*0.5).
    wins = build_overlapping_windows((96, 96, 64), 64, 0.5)
    assert len(wins) == 4
    x = np.asarray([0.25])
    z = np.asarray([-0.25])
    weights = [
        _soft_voronoi_planar_weights(
            x,
            z,
            win,
            wins,
            stride=0.5,
            tile_span=1.0,
            temperature=0.15,
        )[0]
        for win in wins
    ]
    assert weights == pytest.approx([0.25] * 4, abs=1e-8)
    assert sum(weights) == pytest.approx(1.0, abs=1e-8)


def test_soft_voronoi_does_not_fade_outer_world_border():
    from core.anchorworld.world_multidiffusion import _soft_voronoi_planar_weights

    wins = build_overlapping_windows((96, 64, 64), 64, 0.5)
    weight = _soft_voronoi_planar_weights(
        np.asarray([-0.4]),
        np.asarray([0.0]),
        wins[0],
        wins,
        stride=0.5,
        tile_span=1.0,
        temperature=0.15,
    )
    assert weight[0] == pytest.approx(1.0, abs=1e-8)


def test_core_halo_output_masks_partition_boundary_without_duplicates():
    from core.anchorworld.world_multidiffusion import _hard_voronoi_planar_mask

    wins = build_overlapping_windows((96, 64, 64), 64, 0.5)
    x = np.linspace(0.0, 0.5, 101)
    z = np.zeros_like(x)
    masks = [
        _hard_voronoi_planar_mask(
            x,
            z,
            win,
            wins,
            stride=0.5,
            tile_span=1.0,
        )
        for win in wins
    ]
    coverage = np.stack(masks, axis=0).sum(axis=0)
    assert np.all(coverage == 1)
    # The exact x=0.25 tie belongs deterministically to the lower-index window.
    assert masks[0][50]
    assert not masks[1][50]


def test_exclusive_decode_aabb_1x6_covers_without_overlap():
    from core.anchorworld.world_multidiffusion import exclusive_decode_aabb

    world, wins = build_window_plan(6, 1, window_size=64, overlap_ratio=0.5)
    assert world == (224, 64, 64)
    assert len(wins) == 6

    aabbs = [exclusive_decode_aabb(w, wins, world) for w in wins]
    # Tile-aligned full 64 slabs; half-stride windows are decode-skipped (empty).
    # origins: 0,32,64,96,128,160
    assert aabbs[0][0] == (0, 64)
    assert aabbs[1][0] == (0, 0)  # origin 32 — sampling only
    assert aabbs[2][0] == (64, 128)
    assert aabbs[3][0] == (0, 0)  # origin 96
    assert aabbs[4][0] == (128, 192)
    assert aabbs[5][0] == (192, 224)  # remainder → last window (origin 160)
    # y/z full height/depth for decode owners on a 1x6 row
    for i, aabb in enumerate(aabbs):
        if aabb[0][0] == aabb[0][1]:
            continue  # empty owner
        assert aabb[1] == (0, 64)
        assert aabb[2] == (0, 64)

    # Partition: every integer x in [0,224) belongs to exactly one decode owner
    owner = np.full(224, -1, dtype=np.int32)
    for i, ((x0, x1), _, _) in enumerate(aabbs):
        if x0 == x1:
            continue
        assert np.all(owner[x0:x1] < 0)
        owner[x0:x1] = i
    assert np.all(owner >= 0)


def test_exclusive_decode_aabb_2x2():
    from core.anchorworld.world_multidiffusion import exclusive_decode_aabb

    world, wins = build_window_plan(2, 2, window_size=64, overlap_ratio=0.5)
    assert world == (96, 96, 64)
    aabbs = {w.index: exclusive_decode_aabb(w, wins, world) for w in wins}
    # (0,0): owns full first tile on x and y; voxel z (vertical) stays full
    w00 = next(w for w in wins if w.grid_index == (0, 0, 0))
    assert aabbs[w00.index][0] == (0, 64)
    assert aabbs[w00.index][1] == (0, 64)
    assert aabbs[w00.index][2] == (0, 64)
    # Half-stride (1,0)/(0,1) skipped on the cut axis; corner (1,1) takes remainders
    w10 = next(w for w in wins if w.grid_index == (1, 0, 0))
    w01 = next(w for w in wins if w.grid_index == (0, 1, 0))
    w11 = next(w for w in wins if w.grid_index == (1, 1, 0))
    assert aabbs[w10.index][0] == (64, 96)  # remainder along x for this y-row
    assert aabbs[w01.index][1] == (64, 96)  # remainder along y for this x-col
    assert aabbs[w11.index][0] == (64, 96)
    assert aabbs[w11.index][1] == (64, 96)
    assert aabbs[w11.index][2] == (0, 64)


def test_center_keep_weights_interior_is_one_hot_and_seam_blends():
    from core.anchorworld.center_blend import center_keep_weights

    _, wins = build_window_plan(2, 2, window_size=64, overlap_ratio=0.5)
    # Near the first window center (31.5, 31.5): only that window.
    interior = np.array([[16, 16, 30]], dtype=np.float64)
    w = center_keep_weights(interior, wins, band=16.0)
    assert w.shape == (1, 4)
    assert w[0].sum() == pytest.approx(1.0)
    assert w[0, 0] == pytest.approx(1.0, abs=1e-6)

    # Bisector x=47.5 between centers 31.5 and 63.5, away from the y seam.
    seam = np.array([[47.5, 16, 30]], dtype=np.float64)
    w = center_keep_weights(seam, wins, band=16.0)
    assert w[0].sum() == pytest.approx(1.0)
    assert w[0, 0] == pytest.approx(w[0, 1], abs=0.05)
    assert w[0, 0] > 0.4
    assert w[0, 2] < 0.05 and w[0, 3] < 0.05


def test_overlap_probability_crossfade_handles_inf_and_prunes_ghosts():
    from core.anchorworld.world_multidiffusion import _crossfade_opacity_logits

    logits, keep = _crossfade_opacity_logits(
        np.asarray([np.inf, 0.0, -np.inf]),
        np.asarray([0.5, 0.5, 0.5]),
        min_opacity=0.01,
    )
    probability = 1.0 / (1.0 + np.exp(-logits))
    assert probability[:2] == pytest.approx([0.5, 0.25], abs=1e-6)
    assert keep.tolist() == [True, True, False]


def test_overlap_coverage_mode_preserves_combined_opacity():
    """1-(1-p)^w copies recombine via OR to exactly p when Σw = 1."""
    from core.anchorworld.world_multidiffusion import _crossfade_opacity_logits

    p = 0.9
    logit = float(np.log(p / (1.0 - p)))
    # two equal copies at a seam (w = 0.5)
    l1, _ = _crossfade_opacity_logits(
        np.asarray([logit]), np.asarray([0.5]), min_opacity=0.0, mode="coverage"
    )
    l2, _ = _crossfade_opacity_logits(
        np.asarray([logit]), np.asarray([0.5]), min_opacity=0.0, mode="coverage"
    )
    p1 = 1.0 / (1.0 + np.exp(-l1[0]))
    p2 = 1.0 / (1.0 + np.exp(-l2[0]))
    assert p1 == pytest.approx(1.0 - np.sqrt(1.0 - p), abs=1e-6)
    # combined coverage must equal the original saturated gaussian
    assert 1.0 - (1.0 - p1) * (1.0 - p2) == pytest.approx(p, abs=1e-6)

    # four-way junction: weights sum to one across four windows
    weights = np.asarray([0.4, 0.3, 0.2, 0.1])
    logits, _ = _crossfade_opacity_logits(
        np.full(4, logit), weights, min_opacity=0.0, mode="coverage"
    )
    pj = 1.0 / (1.0 + np.exp(-logits))
    assert 1.0 - np.prod(1.0 - pj) == pytest.approx(p, abs=1e-6)

    # pure-anchor window (w=1) keeps opacity unchanged
    l_full, _ = _crossfade_opacity_logits(
        np.asarray([logit]), np.asarray([1.0]), min_opacity=0.0, mode="coverage"
    )
    assert 1.0 / (1.0 + np.exp(-l_full[0])) == pytest.approx(p, abs=1e-6)
