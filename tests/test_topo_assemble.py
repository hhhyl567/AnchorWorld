"""topo_assemble 单测：段收割、中心线、重采样、刚性对齐、装配、补缝。"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_assemble import (
    Segment,
    _polyline_len,
    _tangents,
    assemble_band,
    close_planar_gaps,
    harvest_segments,
    resample_polyline,
)

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _wall_world(cols, z0=4, z1=9, pillar_top=18):
    """平地 slab + 指定列长柱（grown 段）。"""
    parts = [_col(x, y, range(z0, z1 + 1)) for x in range(GRID[0]) for y in range(GRID[1])]
    for x, y in cols:
        parts.append(_col(x, y, range(z1 + 1, pillar_top + 1)))
    return np.concatenate(parts, axis=0)


def test_polyline_len_and_tangents():
    p = np.array([[0, 0], [3, 0], [3, 4]], dtype=np.float64)
    assert _polyline_len(p) == pytest.approx(7.0)
    t = _tangents(np.array([[0, 0], [5, 0], [10, 0]], dtype=np.float64))
    assert np.allclose(t, 0.0)  # 直线切向 = 0
    t2 = _tangents(np.array([[0, 0], [0, 5], [0, 10]], dtype=np.float64))
    assert np.allclose(t2, np.pi / 2)


def test_resample_polyline_uniform():
    p = np.array([[0, 0], [10, 0]], dtype=np.float64)
    pts, s = resample_polyline(p, step=2.0)
    assert np.allclose(np.diff(s), 2.0)
    assert pts[0].tolist() == [0, 0] and pts[-1].tolist() == [10, 0]
    # 旋转不变性：重采样点数与长度相关，与方向无关
    p2 = np.array([[0, 0], [0, 10]], dtype=np.float64)
    pts2, s2 = resample_polyline(p2, step=2.0)
    assert len(pts2) == len(pts)


def test_harvest_segments_basic():
    # 一个 L 形 grown 段 + 一个远处孤立 grown 柱
    l_cols = [(10, y) for y in range(5, 15)] + [(x, 14) for x in range(10, 16)]
    world = _wall_world(l_cols + [(25, 25)])
    segs = harvest_segments(
        world, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=8, min_cols=8
    )
    assert len(segs) == 1  # 孤立柱 < min_cols 被过滤
    seg = segs[0]
    assert seg.n_cols == 15  # L 形 10+6−1 拐角
    assert seg.length > 10  # L 形中心线长
    # 剖面高度守恒：柱内体素相对地面的最大值 = 18 − g
    sample = next(iter(seg.cols.values()))
    assert int(sample[2].max()) >= 8


def test_harvest_ground_reference():
    """剖面相对各柱 p15 地面：整体抬高一格的柱，相对剖面不变（平移不变性）。"""
    world = np.concatenate([
        _col(10, 5, range(4, 20)),   # 柱体：底 4 顶 19
        _col(10, 6, range(6, 22)),   # 邻柱整体抬高 2
    ], axis=0)
    segs = harvest_segments(
        world, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=2, min_cols=2
    )
    assert len(segs) == 1
    profs = sorted(tuple(c[2].tolist()) for c in segs[0].cols.values())
    assert profs[0] == profs[1]  # 相对地面剖面逐值相同（地面基准各归各）


def test_assemble_band_rigid_alignment_preserves_geometry():
    """直边装配直段：旋转 90° 后逐点距离保持、高度守恒。"""
    # 段：沿 x 的 8 柱墙（中心线 y=5），柱高剖面 10..17 变化
    cols = {}
    for i, x in enumerate(range(2, 10)):
        cols[(x, 5)] = (float(x - 2), np.array([0.0, 0.0]), np.array([0, 1, 2, i + 2]))
    seg = Segment(
        np.array([[x, 5] for x in range(2, 10)], dtype=np.float64), cols, 7.0
    )
    # 边：沿 y 的直线（旋转 90°）
    edge = [(20, y) for y in range(5, 13)]
    out = assemble_band([edge], [seg], z_ref=26, step=1.0)
    assert out.shape[0] > 0
    # 全部体素 x≈20（沿 y 竖排）
    assert np.abs(out[:, 1] - 20).max() <= 1
    ys = sorted(set(out[:, 2].tolist()))
    assert max(ys) - min(ys) >= 6  # 覆盖边长
    # 高度守恒：最大 z_rel = 2+7=9 → z = 26+9 = 35
    assert out[:, 3].max() == 35


def test_assemble_band_splices_short_segments():
    """边长于任何库段 → 多段搭接覆盖全边。"""
    cols = {(x, 5): (float(x - 2), np.array([0.0, 0.0]), np.array([0, 1, 2])) for x in range(2, 7)}
    seg = Segment(np.array([[x, 5] for x in range(2, 7)], dtype=np.float64), cols, 4.0)
    edge = [(3, y) for y in range(2, 22)]  # 长 19 ≫ 段长 4
    out = assemble_band([edge], [seg], z_ref=26, step=1.0)
    ys = sorted(set(out[:, 2].tolist()))
    assert len(ys) >= 18  # 搭接基本覆盖全边


def test_assemble_rejects_empty_library():
    with pytest.raises(ValueError):
        assemble_band([[(0, 0), (5, 0)]], [], z_ref=26)


def test_close_planar_gaps_seals_seam():
    # 两段墙之间 1 柱缝
    parts = [_col(x, 10, range(26, 34)) for x in range(4, 10)]
    parts += [_col(x, 10, range(26, 34)) for x in range(11, 17)]
    coords = np.concatenate(parts, axis=0)
    band = np.zeros(GRID, dtype=bool)
    band[2:20, 10] = True
    out = close_planar_gaps(coords, band, iterations=1, z_ref=26)
    occ = np.zeros(GRID, dtype=bool)
    occ[out[:, 1], out[:, 2]] = True
    assert occ[10, 10]  # 缝被填上
    assert not occ[10, 12]  # 带外不补


def test_close_planar_gaps_band_confinement():
    coords = _col(5, 5, range(26, 30))
    band = np.zeros(GRID, dtype=bool)  # 全 False：没有带 → 不补
    out = close_planar_gaps(coords, band, iterations=1, z_ref=26)
    assert len(out) == len(coords)


def test_assembly_polarity_agnostic():
    """装配只搬相对地面剖面：同一库段可用于抬高/下凹（符号由 compose 极性管）。"""
    cols = {(x, 5): (float(x - 2), np.array([0.0, 0.0]), np.array([-2, -1, 0, 1])) for x in range(2, 8)}
    seg = Segment(np.array([[x, 5] for x in range(2, 8)], dtype=np.float64), cols, 5.0)
    edge = [(20, y) for y in range(5, 11)]
    out = assemble_band([edge], [seg], z_ref=26, step=1.0)
    assert out[:, 3].min() == 24  # z_ref + (-2)：下挖剖面原样保留
    assert out[:, 3].max() == 27  # z_ref + 1


def test_close_planar_gaps_fill_within_band():
    # 带内只有一根柱 → fill_within_band 把带内未占柱全填上
    coords = _col(5, 5, range(26, 32))
    band = np.zeros(GRID, dtype=bool)
    band[4:8, 3:8] = True
    out = close_planar_gaps(
        coords, band, iterations=0, z_ref=26, fill_within_band=True
    )
    occ = np.zeros(GRID, dtype=bool)
    occ[out[:, 1], out[:, 2]] = True
    assert occ[6, 6]  # 带内未占柱被填
    assert not occ[10, 10]  # 带外不填
    # 新填柱有高度（z ≥ z_ref）
    assert out[(out[:, 1] == 6) & (out[:, 2] == 6)][:, 3].min() == 26
