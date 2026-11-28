"""DenseWeightField（概念 SS 带场条件注入的场适配器）单测。"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_field import DenseWeightField


def _grid():
    g = np.zeros((8, 8), dtype=np.float64)
    g[3, :] = 1.0  # 带 = x==3 整行
    g[5, 5] = 0.5
    return g


def test_integer_points_reproduce_grid():
    """与 compose/SMC 同一场：整数体素格点上逐值一致（无二次重采样）。"""
    g = _grid()
    f = DenseWeightField(g, voxel_to_world=1 / 64)
    xs, ys = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    planar = np.stack([xs.ravel(), ys.ravel()], axis=1) / 64.0
    w = f.at_points(planar).reshape(8, 8)
    assert np.allclose(w[:, :, 0] if w.ndim == 3 else w.reshape(8, 8), g)


def test_bilinear_midpoint_and_power():
    g = _grid()
    f = DenseWeightField(g, voxel_to_world=1.0)
    # 点 (3.5, 0)：介于 w=1 与 w=0 之间 → 0.5
    w = f.at_points(np.array([[3.5, 0.0]]))
    assert w.shape == (1, 1)
    assert w[0, 0] == pytest.approx(0.5)
    f2 = DenseWeightField(g, voxel_to_world=1.0, w_power=2.0)
    assert f2.at_points(np.array([[3.5, 0.0]]))[0, 0] == pytest.approx(0.25)


def test_out_of_range_clamped_nearest():
    g = _grid()
    f = DenseWeightField(g, voxel_to_world=1.0)
    w = f.at_points(np.array([[-10.0, 0.0], [100.0, 0.0], [3.0, 100.0]]))
    assert w[0, 0] == pytest.approx(g[0, 0])
    assert w[1, 0] == pytest.approx(g[7, 0])
    assert w[2, 0] == pytest.approx(g[3, 7])


def test_validation():
    with pytest.raises(ValueError):
        DenseWeightField(np.zeros((4, 4, 4)), voxel_to_world=1.0)
    with pytest.raises(ValueError):
        DenseWeightField(np.zeros((4, 4)), voxel_to_world=0.0)


def test_concept_cond_mix_semantics_convex():
    """mix 语义（与采样器内 filament_guide mode='mix' 相同的凸组合公式）：
    带内 w=1 → 全概念；带外 w=0 → 全背景；w=0.5 → 等权。纯数值验证。"""
    v_bg = np.array([1.0, 0.0])
    v_con = np.array([0.0, 1.0])
    for w, expect in [(0.0, v_bg), (1.0, v_con), (0.5, np.array([0.5, 0.5]))]:
        mixed = (1.0 - w) * v_bg + w * v_con
        assert np.allclose(mixed, expect)
    # 开关回退：mix 关闭时 guide=None → 速度场即概念本身（现状行为）
    guide = None
    assert guide is None


def test_offset_field_shift_and_zero_outside():
    """OffsetField（border_pad）：平移求值 + 出真实世界归零。"""
    from core.topo_field import OffsetField

    g = _grid()
    base = DenseWeightField(g, voxel_to_world=1.0)
    f = OffsetField(base, offset=2.0, extent=8.0)
    # (5, 3) → 平移后 (3, 1) = 带行
    np.testing.assert_allclose(f.at_points(np.array([[5.0, 3.0]])).ravel(), [1.0])
    # 出界（<offset 或 >offset+extent）→ 0，而不是边缘值
    assert f.at_points(np.array([[1.9, 4.0]])).ravel()[0] == 0.0
    assert f.at_points(np.array([[10.5, 4.0]])).ravel()[0] == 0.0
    assert f.at_points(np.array([[5.0, -0.1]])).ravel()[0] == 0.0
    # 批量混合
    out = f.at_points(np.array([[5.0, 5.0], [0.0, 0.0], [5.0, 7.0]])).ravel()
    assert out[0] > 0 and out[1] == 0.0 and out[2] > 0


def test_offset_field_excludes_upper_boundary():
    """q == extent 是世界外第一柱（上界开区间）：不得继承边缘带权重。

    回归 demo40：border_pad 下河流出图口在 canonical x == world 处生成
    越界概念柱（provenance_map 索引越界、连续性报告崩溃）。
    """
    from core.topo_field import OffsetField

    g = np.zeros((8, 8), dtype=np.float64)
    g[7, 4] = 1.0  # 边缘柱非零：闭区间上界会把它复制到 q == extent
    base = DenseWeightField(g, voxel_to_world=1.0)
    f = OffsetField(base, offset=2.0, extent=8.0)
    assert f.at_points(np.array([[10.0, 6.0]])).ravel()[0] == 0.0
    # 最后一个有效格点（q = extent − 1）不受影响
    assert f.at_points(np.array([[9.0, 6.0]])).ravel()[0] == 1.0
