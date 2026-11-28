"""供体地面板贴补（paste_donor_plate）与段平滑度判据（segment_top_jitter）单测。"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_assemble import Segment, segment_top_jitter
from core.topo_compose import paste_donor_plate

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _slab(z0=4, z1=9, skip=None):
    return np.concatenate(
        [_col(x, y, range(z0, z1 + 1)) for x in range(32) for y in range(32)
         if (x, y) != skip],
        axis=0,
    )


def test_paste_donor_plate_basic():
    env = _slab()  # g_env=4
    donor = _slab(z0=8, z1=13)  # g_con=8，h=z-8
    w = np.zeros(donor.shape[0]); w[donor[:, 1] == 10] = 1.0
    out, prov = paste_donor_plate(
        env, [donor], [w], grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        plate_h=2, z_lo=0, z_hi=31,
    )
    # 带内柱 (10,y)：供体板 h∈{0,1} → z'=g_env+{0,1}=4,5，标记概念
    assert prov[10, 5, 4] == 1 and prov[10, 5, 5] == 1
    assert prov[10, 5, 6] == 0  # 板上无
    assert prov[11, 5].sum() == 0  # 带外无板
    # 体素被加入（与环境 slab 重叠处去重）
    assert out.shape[0] >= env.shape[0]


def test_paste_donor_plate_union_covers_sparse_donor():
    """供体 A 只有半个带的板、供体 B 另半个 → 并集全覆盖。"""
    env = _slab()
    da = _slab(z0=8, z1=13, skip=None)
    da = da[~((da[:, 1] == 10) & (da[:, 2] >= 16))]  # A 缺上半
    db = _slab(z0=8, z1=13, skip=None)
    db = db[~((db[:, 1] == 10) & (db[:, 2] < 16))]   # B 缺下半
    wa = (da[:, 1] == 10).astype(np.float64)
    wb = (db[:, 1] == 10).astype(np.float64)
    out, prov = paste_donor_plate(
        env, [da, db], [wa, wb], grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        plate_h=2, z_lo=0, z_hi=31,
    )
    assert prov[10, 3].sum() > 0 and prov[10, 28].sum() > 0  # 两半都被覆盖


def test_paste_donor_plate_empty_donor():
    env = _slab()
    out, prov = paste_donor_plate(
        env, [np.zeros((0, 4), dtype=np.int64)], [np.zeros(0)],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1,
    )
    assert out.shape == env.shape
    assert prov.sum() == 0


def test_segment_top_jitter():
    # 平滑段：相邻柱顶一致 → jitter 0
    cols = {(x, 5): (float(x), np.zeros(2), np.array([0, 1, 8])) for x in range(8)}
    smooth = Segment(np.array([[x, 5] for x in range(8)], dtype=np.float64), cols, 7.0)
    assert segment_top_jitter(smooth) == 0.0
    # 锯齿段：交替 8/16 → 相邻跳变 8
    cols2 = {(x, 5): (float(x), np.zeros(2), np.array([0, 1, 8 if x % 2 == 0 else 16])) for x in range(8)}
    jaggy = Segment(np.array([[x, 5] for x in range(8)], dtype=np.float64), cols2, 7.0)
    assert segment_top_jitter(jaggy) == pytest.approx(8.0)
