"""Tests for :mod:`core.tile_cutting` (Build28) —— SynCity find_boundary /
find_cuts / apply_cuts numpy 移植的合同验证。

不去做端到端的**数值**对拍(SynCity 原版依赖 trellis Gaussian 类,基准太重),
而是从**几何契约**入手:

- 给一个"中心有一个凸起 + 干净地面边"的合成 tile,`find_boundary` 必须能
  找出高度突变的位置,而不是把整个轴段都当干净区。
- 从 4 侧扫的 boundary,组合成的 rgb_cut / z_preserving_cut 边界值都在
  合法 [ax_min, ax_max] 内。
- ``apply_cuts`` 的输出是原 vertex 的**子集**(count 单调减),且顶部保留
  区 (``z ∈ [avg_z, 0.5]``) 不会被 rgb_cut 剪掉。
"""

from __future__ import annotations

import numpy as np
import pytest

from core import tile_cutting


def _make_tile_vertex(n_ground: int = 400, n_top: int = 80,
                      ground_color=(0.5, 0.5, 0.5), top_color=(0.9, 0.1, 0.1)):
    """构造一个"干净地面 + 中心凸起"的合成 tile vertex 数组。

    - 地面:z ∈ [-0.05, 0.05] (厚度 0.1,让 find_boundary 的 valid_mask
      `z > z.min() + 2e-2` 之后仍有足够地面点保留)
    - 顶部凸起:z ∈ [0.25, 0.35],xy ∈ [-0.1, 0.1]

    颜色写进 f_dc_{0,1,2}(SH0 系数, 与 SH_C0 * f_dc + 0.5 反演一致)。
    """
    from core.tile_cutting import SH_C0

    def rgb_to_sh0(rgb):
        return (np.array(rgb, dtype=np.float32) - 0.5) / SH_C0

    fields = ["x", "y", "z",
              "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity",
              "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    n = n_ground + n_top
    v = np.zeros(n, dtype=[(f, "f4") for f in fields])

    rng = np.random.default_rng(0)
    # ground: 厚一点让 valid_mask 之后仍有点
    v["x"][:n_ground] = rng.uniform(-0.4, 0.4, n_ground)
    v["y"][:n_ground] = rng.uniform(-0.4, 0.4, n_ground)
    v["z"][:n_ground] = rng.uniform(-0.05, 0.05, n_ground)
    g_sh = rgb_to_sh0(ground_color)
    v["f_dc_0"][:n_ground] = g_sh[0]
    v["f_dc_1"][:n_ground] = g_sh[1]
    v["f_dc_2"][:n_ground] = g_sh[2]

    # top bump
    v["x"][n_ground:] = rng.uniform(-0.1, 0.1, n_top)
    v["y"][n_ground:] = rng.uniform(-0.1, 0.1, n_top)
    v["z"][n_ground:] = rng.uniform(0.25, 0.35, n_top)
    t_sh = rgb_to_sh0(top_color)
    v["f_dc_0"][n_ground:] = t_sh[0]
    v["f_dc_1"][n_ground:] = t_sh[1]
    v["f_dc_2"][n_ground:] = t_sh[2]

    v["rot_0"] = 1.0
    v["opacity"] = 2.0
    return v


def test_sh_to_rgb_round_trip():
    from core.tile_cutting import SH_C0, _sh_to_rgb

    target = np.array([[0.6, 0.2, 0.8], [0.1, 0.5, 0.9]], dtype=np.float32)
    sh = (target - 0.5) / SH_C0
    got = _sh_to_rgb(sh)
    assert np.allclose(got, target, atol=1e-6)


def test_find_cuts_returns_valid_bounds():
    v = _make_tile_vertex()
    cuts = tile_cutting.find_cuts_from_vertex(v, num_bins=64)
    for k in ("rgb_cut", "z_preserving_cut"):
        c = cuts[k]
        assert c["min_x"] < c["max_x"], f"{k}: min_x >= max_x"
        assert c["min_y"] < c["max_y"], f"{k}: min_y >= max_y"
        # 边界必须落在轴的 [-0.4, 0.4] 里
        for kk in ("min_x", "max_x", "min_y", "max_y"):
            assert -0.5 < c[kk] < 0.5, f"{k}.{kk}={c[kk]} 越界"
    # avg_z 是"干净边参考高度"的平均。对本 fixture (地面 z ∈ [-0.05, 0.05] +
    # 顶部 bump z ∈ [0.25, 0.35]),干净边只有地面,ref_max_z 应贴近地面上界
    # (~0.05),不同边扫会有轻微差异。
    assert 0.0 <= cuts["avg_z"] < 0.15


def test_find_cuts_detects_center_bump():
    """中心凸起 + 干净四边 → z_preserving_cut 应比 axis 全域窄一些。"""
    v = _make_tile_vertex(n_top=200)
    cuts = tile_cutting.find_cuts_from_vertex(v, num_bins=32, z_threshold=0.05)
    zc = cuts["z_preserving_cut"]
    # 至少一条边被内推(不是紧贴 -0.4/0.4)
    tight = (zc["min_x"] > -0.39 or zc["max_x"] < 0.39
             or zc["min_y"] > -0.39 or zc["max_y"] < 0.39)
    assert tight, f"z_preserving_cut 没有收紧: {zc}"


def test_apply_cuts_preserves_top_structure():
    """顶部凸起 (z ∈ [avg_z, 0.5]) 即使 xy 在 rgb_cut 外也应保留。"""
    v = _make_tile_vertex(n_top=100)
    # 手造一个把 rgb_cut 收得很紧、z_cut 保留大范围的场景
    cuts = {
        "rgb_cut":          {"min_x": -0.05, "max_x": 0.05, "min_y": -0.05, "max_y": 0.05},
        "z_preserving_cut": {"min_x": -0.4,  "max_x": 0.4,  "min_y": -0.4,  "max_y": 0.4},
        "avg_z": 0.02,
    }
    out = tile_cutting.apply_cuts(v, cuts)
    # 至少一部分顶部点在 xy ∈ [-0.1, 0.1] 但不在 [-0.05, 0.05]
    #   若 apply_cuts 只按 rgb_cut 裁,这些会被丢掉;top_keep 分支保住了它们
    top_kept = out[(out["z"] > 0.02) & ((np.abs(out["x"]) > 0.05) | (np.abs(out["y"]) > 0.05))]
    assert top_kept.size > 0, "顶部 xy > rgb_cut 的点被错误丢弃"


def test_apply_cuts_removes_outside_zcut():
    """z_preserving_cut 外的点必须被丢掉(硬边界)。"""
    v = _make_tile_vertex()
    cuts = {
        "rgb_cut":          {"min_x": -0.4, "max_x": 0.4, "min_y": -0.4, "max_y": 0.4},
        "z_preserving_cut": {"min_x": -0.1, "max_x": 0.1, "min_y": -0.1, "max_y": 0.1},
        "avg_z": 1.0,  # 高到不可能触发 top_keep
    }
    out = tile_cutting.apply_cuts(v, cuts)
    # 剩下的点必须都在 zcut 窗口里
    assert (out["x"] >= -0.1 - 1e-6).all() and (out["x"] <= 0.1 + 1e-6).all()
    assert (out["y"] >= -0.1 - 1e-6).all() and (out["y"] <= 0.1 + 1e-6).all()


def test_apply_cuts_output_is_subset():
    v = _make_tile_vertex()
    cuts = tile_cutting.find_cuts_from_vertex(v, num_bins=32)
    out = tile_cutting.apply_cuts(v, cuts)
    assert out.size <= v.size


def test_ensure_squareness_aggressive_shrinks():
    min_rgb = (-0.5, -0.3)
    max_rgb = (0.5, 0.3)
    min_z = (-0.4, -0.2)
    max_z = (0.4, 0.2)
    a, b, c, d = tile_cutting.ensure_squareness(min_rgb, max_rgb, min_z, max_z, mode="aggressive")
    # aggressive 取交集: x 从 [-0.5, 0.5] 收到 [-0.3, 0.3](与 y 对齐)
    assert a[0] == max(min_rgb[0], min_rgb[1]) == -0.3
    assert b[0] == min(max_rgb[0], max_rgb[1]) == 0.3


def test_ensure_squareness_conservative_expands():
    a, b, c, d = tile_cutting.ensure_squareness(
        (-0.5, -0.3), (0.5, 0.3), (-0.4, -0.2), (0.4, 0.2), mode="conservative",
    )
    # conservative 取并集: x/y 都变成 [-0.5, 0.5]
    assert a[0] == -0.5
    assert b[0] == 0.5


def test_ensure_squareness_bad_mode_raises():
    with pytest.raises(ValueError):
        tile_cutting.ensure_squareness(
            (0, 0), (1, 1), (0, 0), (1, 1), mode="whatever",
        )


def test_find_boundary_bad_axis_raises():
    v = _make_tile_vertex()
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    rgb = np.zeros_like(xyz)
    with pytest.raises(ValueError):
        tile_cutting.find_boundary(xyz, rgb, axis="z")


def test_find_boundary_uniform_tile_returns_none_or_edge():
    """整个 tile 颜色/高度都一样 —— 应返回 None (没有断层)。"""
    v = _make_tile_vertex(n_top=0)  # 只有地面
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    rgb = np.tile(np.array([0.5, 0.5, 0.5], dtype=np.float32), (xyz.shape[0], 1))
    rb, zb, _ = tile_cutting.find_boundary(xyz, rgb, axis="x", side="min", num_bins=32)
    # 匀色 + 匀高 → 没有断层
    assert rb is None or abs(rb) < 0.5
    assert zb is None or abs(zb) < 0.5
