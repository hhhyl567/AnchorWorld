"""带内清理（clear_band_columns）单测——贴地概念外观通道的几何语义。"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import clear_band_columns

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _world():
    """平地 slab z=4..9 + 带内（x=10）树 z=10..20。"""
    parts = [_col(x, y, range(4, 10)) for x in range(32) for y in range(32)]
    parts += [_col(10, y, range(10, 21)) for y in range(32)]
    return np.concatenate(parts, axis=0)


def test_clear_band_core_keeps_plate_removes_trees():
    w = np.zeros(GRID); w[10, :] = 1.0
    cd = _world()
    wv = w[cd[:, 1], cd[:, 2]]
    out = clear_band_columns(
        cd, wv, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        ground_keep=2, clear_thresh=0.5,
    )
    band = out[out[:, 1] == 10]
    assert band.shape[0] > 0
    assert band[:, 3].max() < 10  # 树全清
    assert band[:, 3].min() == 4  # 地壳在
    # 有树柱的地面估计 g=6（p15 落在树冠下沿）：地壳 z≤6 + 薄板 e<2 → {4,5,6,7}
    assert set(np.unique(band[:, 3]).tolist()) == {4, 5, 6, 7}
    # 带外不动
    off = out[out[:, 1] == 11]
    assert off[:, 3].max() == 9 and off[:, 3].min() == 4


def test_clear_band_shoulder_taper():
    """肩带 w=0.5：按 (1−w)·e_max 渐缩（部分保留）。"""
    w = np.zeros(GRID); w[10, :] = 0.5
    cd = _world()
    wv = w[cd[:, 1], cd[:, 2]]
    out = clear_band_columns(
        cd, wv, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        ground_keep=2, clear_thresh=0.6,  # 0.5 < 0.6：薄板规则不触发，纯渐缩
    )
    band = out[out[:, 1] == 10]
    # g=6（p15），e_max=14（树顶 20 − 6），保留 e ≤ 0.5·14=7 → z ≤ 13
    assert band[:, 3].max() == 13
    assert band[:, 3].max() > 9  # 比全清留得多


def test_clear_band_off_band_untouched_and_validation():
    cd = _world()
    out = clear_band_columns(
        cd, np.zeros(cd.shape[0]), grid_shape=GRID, ground_pct=15.0, smooth_k=1
    )
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(out) == key(cd)  # w=0 全留
    with pytest.raises(ValueError):
        clear_band_columns(cd, np.zeros(3), grid_shape=GRID)
    with pytest.raises(ValueError):
        clear_band_columns(cd, np.zeros(cd.shape[0]), grid_shape=GRID, ground_keep=0)


def test_clear_band_empty():
    out = clear_band_columns(
        np.zeros((0, 4), dtype=np.int64), np.zeros(0), grid_shape=GRID
    )
    assert out.shape == (0, 4)


# ── RePaint 硬约束基底 ───────────────────────────────────────────────────────


def test_repaint_known_math():
    import torch

    from core.topo_compose import repaint_known

    z = torch.full((1, 2, 4), 99.0)
    z_init = torch.full((1, 2, 4), 2.0)
    eps = torch.full((1, 2, 4), -3.0)
    mask = torch.zeros((1, 2, 4), dtype=torch.bool)
    mask[0, 0, :2] = True
    # t=1：带内 = ε_known
    out = repaint_known(z, z_init, eps, mask, 1.0)
    assert torch.allclose(out[0, 0, :2], eps[0, 0, :2])
    assert torch.allclose(out[0, 0, 2:], z[0, 0, 2:])  # 掩码外不动
    # t=0：带内 = z_slab
    out0 = repaint_known(z, z_init, eps, mask, 0.0)
    assert torch.allclose(out0[0, 0, :2], z_init[0, 0, :2])
    # 中间：线性插值
    outm = repaint_known(z, z_init, eps, mask, 0.25)
    assert torch.allclose(outm[0, 0, :2], 0.75 * z_init[0, 0, :2] + 0.25 * eps[0, 0, :2])
    with pytest.raises(ValueError):
        repaint_known(z, z_init, eps, mask, 1.5)


# ── 骨架残余段闭合（close_skeleton_gaps） ────────────────────────────────────


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def test_close_skeleton_gaps_top_interp():
    """抬高型：带上一段低洼 run 被两侧实测柱顶插值填补。"""
    from core.topo_compose import close_skeleton_gaps

    # 带 = x==10 整列；柱顶 y=5..8 低洼（z 到 10），两侧高（z 到 18）
    parts = [_col(10, y, range(4, 10)) for y in range(32)]
    for y in list(range(0, 5)) + list(range(9, 32)):
        parts.append(_col(10, y, range(10, 19)))  # 达标柱（生长 15）
    for y in range(5, 9):
        parts.append(_col(10, y, range(10, 11)))  # 低洼 run（生长 1 < 4）
    cd = np.concatenate(parts, axis=0)
    w = np.zeros(GRID); w[10, :] = 1.0
    # served = 高柱（达标锚点）；低洼 run（y=5..8）未达标
    served = np.zeros(GRID, dtype=bool)
    for y in list(range(0, 5)) + list(range(9, 32)):
        served[10, y] = True
    out, prov, stats = close_skeleton_gaps(
        cd, w, served,
        band_thresh=0.5, ground_pct=15.0, smooth_k=1, fill_mode="top",
        max_span=8, z_lo=0, z_hi=31,
    )
    assert stats["n_filled_cols"] > 0
    # 填补柱从地面填到插值高度
    z5 = set(out[(out[:, 1] == 10) & (out[:, 2] == 5)][:, 3].tolist())
    assert max(z5) >= 14  # 两侧顶 18 → 插值≈18
    assert z5 == set(range(min(z5), max(z5) + 1))  # 实心
    assert prov[10, 5].sum() > 0  # 填补体素标概念


def test_close_skeleton_gaps_served_untouched():
    """全部达标 → 不动。"""
    from core.topo_compose import close_skeleton_gaps

    cd = np.concatenate([_col(10, y, range(4, 19)) for y in range(32)], axis=0)
    w = np.zeros(GRID); w[10, :] = 1.0
    out, prov, stats = close_skeleton_gaps(
        cd, w, np.ones(GRID, dtype=bool), band_thresh=0.5,
        ground_pct=15.0, smooth_k=1, max_span=8,
    )
    assert stats["n_filled_cols"] == 0
    assert prov.sum() == 0
    assert out.shape == cd.shape


def test_close_skeleton_gaps_plate_mode_and_cap():
    """贴地型：只填薄板；超长 run 超过 hard_cap 时留空。"""
    from core.topo_compose import close_skeleton_gaps

    parts = [_col(10, y, range(4, 10)) for y in range(32)]  # 带内全平地
    cd = np.concatenate(parts, axis=0)
    w = np.zeros(GRID); w[10, :] = 1.0
    served = np.zeros(GRID, dtype=bool)
    served[10, 0] = True
    served[10, 31] = True
    out, prov, stats = close_skeleton_gaps(
        cd, w, served, band_thresh=0.5, ground_pct=15.0, smooth_k=1,
        fill_mode="plate", plate_h=2, max_span=4, hard_cap=64,
    )
    # 两端锚点间的 run（29 柱）逐轮放宽后被闭合；填补体素只有 2 层薄板
    # （柱内 z=4..9 是原环境 slab；plate 模式只补 [g, g+plate_h)=[4,5]）
    pv = prov[10, 15]
    assert pv.sum() == 2  # 恰好 2 层
    assert prov[10, 15, 4] == 1 and prov[10, 15, 5] == 1
    assert prov[10, 15, 6:].sum() == 0
    assert stats["n_filled_cols"] > 0


def test_close_skeleton_gaps_validation():
    from core.topo_compose import close_skeleton_gaps

    cd = _col(0, 0, [4, 5])
    w = np.zeros(GRID)
    with pytest.raises(ValueError):
        close_skeleton_gaps(cd, w, np.zeros(GRID, dtype=bool), fill_mode="bogus")
    with pytest.raises(ValueError):
        close_skeleton_gaps(cd, w, np.zeros((8, 8), dtype=bool))
