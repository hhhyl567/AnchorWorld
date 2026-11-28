"""Board-height alignment at Gaussian placement."""

from __future__ import annotations

import numpy as np

from core.anchorworld.decode_logit_blend import align_ground_heights


def test_align_pulls_two_boards_to_one_ground():
    # stride=1, board 0 ground near y=0, board 1 ground near y=2.
    rng = np.random.default_rng(0)
    n = 40
    x0 = np.zeros(n)
    z0 = np.zeros(n)
    y0 = np.linspace(0.0, 1.0, n)  # p15 ≈ 0.15
    x1 = np.ones(n)
    z1 = np.zeros(n)
    y1 = np.linspace(2.0, 3.0, n)  # p15 ≈ 2.15
    y = np.concatenate([y0, y1])
    x = np.concatenate([x0, x1])
    z = np.concatenate([z0, z1])
    shifted, ground = align_ground_heights(
        y, x, z, grid_w=2, grid_h=1, stride=1.0, percentile=15.0, smooth=0
    )
    assert abs(ground[0, 1] - ground[0, 0] - 2.0) < 0.2
    # After alignment both boards' p15 match.
    ix = np.rint(x).astype(int)
    g0 = np.percentile(shifted[ix == 0], 15)
    g1 = np.percentile(shifted[ix == 1], 15)
    assert abs(g0 - g1) < 1e-6
    # Relative height inside a board is unchanged.
    span0 = shifted[ix == 0].max() - shifted[ix == 0].min()
    assert abs(span0 - 1.0) < 1e-6


def test_align_outlier_guard_deep_board_not_raised():
    """深托底柱毒化 p15 的格：guard 回退邻域，整格不再被巨幅抬升。

    3×3 窗格，中心格含 28 体素级深柱（地面 p15≈−9.85，其余格≈0.15）。
    guard 开：中心格保持深（不抬升）；guard 关：中心格被抬到公共地面。
    """
    rng = np.random.default_rng(1)
    n = 40
    ys, xs, zs = [], [], []
    for jy in range(3):
        for jx in range(3):
            base = -10.0 if (jy == 1 and jx == 1) else 0.0
            ys.append(np.linspace(base, base + 1.0, n))
            xs.append(np.full(n, float(jx)))
            zs.append(np.full(n, -float(jy)))
    y = np.concatenate(ys); x = np.concatenate(xs); z = np.concatenate(zs)
    kw = dict(grid_w=3, grid_h=3, stride=1.0, percentile=15.0, smooth=0)
    center = (np.rint(x).astype(int) == 1) & (np.rint(-z).astype(int) == 1)
    corner = (np.rint(x).astype(int) == 0) & (np.rint(-z).astype(int) == 0)

    shifted_g, _ = align_ground_heights(y, x, z, **kw)
    assert np.percentile(shifted_g[center], 15) < -9.0  # 深格不被抬升
    assert abs(np.percentile(shifted_g[corner], 15) - 0.15) < 0.05  # 正常格不变

    shifted_ng, _ = align_ground_heights(y, x, z, outlier_guard=False, **kw)
    assert np.percentile(shifted_ng[center], 15) > -1.0  # 旧行为：深格被抬到地面


def test_align_outlier_guard_two_boards_unchanged():
    """邻域格数不足（两板）时不判定：正常台阶对齐行为与 guard 前一致。"""
    n = 40
    y = np.concatenate([np.linspace(0.0, 1.0, n), np.linspace(2.0, 3.0, n)])
    x = np.concatenate([np.zeros(n), np.ones(n)])
    z = np.zeros(2 * n)
    shifted, _ = align_ground_heights(
        y, x, z, grid_w=2, grid_h=1, stride=1.0, percentile=15.0, smooth=0
    )
    ix = np.rint(x).astype(int)
    assert abs(np.percentile(shifted[ix == 0], 15) - np.percentile(shifted[ix == 1], 15)) < 1e-6


def test_ground_estimator_column_top_immune_to_subsurface_mass():
    """柱顶估计：格内大量地下实心点不拉低地面；points 旧估计会被毒化。"""
    # 20 根地表柱（顶 y≈0..1，平面位置各异）+ 每柱 100 个地下点
    tops_y = np.linspace(0.0, 1.0, 20)
    px = np.arange(20) % 4 * 0.1
    pz = -(np.arange(20) // 4) * 0.1
    y = [tops_y]
    x = [px]
    z = [pz]
    for i in range(20):
        y.append(np.linspace(-30.0, tops_y[i] - 0.01, 100))
        x.append(np.full(100, px[i]))
        z.append(np.full(100, pz[i]))
    y = np.concatenate(y); x = np.concatenate(x); z = np.concatenate(z)
    _, g_top = align_ground_heights(
        y, x, z, grid_w=1, grid_h=1, stride=1.0, percentile=15.0,
        smooth=0, estimator="column_top", outlier_guard=False,
    )
    _, g_pts = align_ground_heights(
        y, x, z, grid_w=1, grid_h=1, stride=1.0, percentile=15.0,
        smooth=0, estimator="points", outlier_guard=False,
    )
    assert abs(g_top[0, 0] - 0.15) < 0.06  # 柱顶 p15 ≈ 地表
    assert g_pts[0, 0] < -20.0  # 点云 p15 被地下质量拉走


def test_ground_displacement_is_continuous_across_board_seam():
    """缝两侧无限接近点的位移差趋于零；constant 保留旧台阶作对照。"""
    n = 20
    x = np.concatenate([np.zeros(n), np.ones(n), [0.49, 0.51]])
    z = np.zeros(2 * n + 2)
    y = np.concatenate([
        np.linspace(0.0, 1.0, n), np.linspace(2.0, 3.0, n), [1.0, 1.0]
    ])
    kw = dict(grid_w=2, grid_h=1, stride=1.0, percentile=15.0,
              smooth=0, outlier_guard=False)
    smooth_y, _ = align_ground_heights(y, x, z, interpolation="bilinear", **kw)
    block_y, _ = align_ground_heights(y, x, z, interpolation="constant", **kw)
    smooth_jump = abs((smooth_y[-1] - y[-1]) - (smooth_y[-2] - y[-2]))
    block_jump = abs((block_y[-1] - y[-1]) - (block_y[-2] - y[-2]))
    assert smooth_jump < 0.1
    assert block_jump > 0.25
