"""auto 通道分派（measure_donor_deviation + dispatch_concept_channel）单测。"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import (
    CHANNEL_FLAT_DEV_P90,
    dispatch_concept_channel,
    measure_donor_deviation,
)

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _slab(z0=8, z1=13, skip=None):
    return np.concatenate(
        [_col(x, y, range(z0, z1 + 1)) for x in range(GRID[0]) for y in range(GRID[1])
         if (x, y) != skip],
        axis=0,
    )


def _wmap(band_x=10):
    w = np.zeros(GRID, dtype=np.float64)
    w[band_x, :] = 1.0
    return w


def test_dispatch_rules():
    # 贴地 → appearance
    assert dispatch_concept_channel({"top_dev_p90": CHANNEL_FLAT_DEV_P90 - 0.5, "polarity": 1}) == "appearance"
    # 抬高 → assemble
    assert dispatch_concept_channel({"top_dev_p90": 8.0, "polarity": 1}) == "assemble"
    # 下凹 → union
    assert dispatch_concept_channel({"top_dev_p90": 3.0, "polarity": -1}) == "union"
    # 阈值边界：恰好等于阈值不算贴地（>= 阈值才进入几何通道判定）
    assert dispatch_concept_channel({"top_dev_p90": CHANNEL_FLAT_DEV_P90, "polarity": 1}) == "assemble"


def test_measure_raised_polarity():
    """抬高供体（带内高柱）→ top_dev 尾部超过环境 → polarity +1。"""
    env = _slab(z0=4, z1=9)
    donor = np.concatenate(
        [_slab(z0=4, z1=9)] + [_col(10, y, range(10, 20)) for y in range(32)],
        axis=0,
    )
    stats = measure_donor_deviation(
        [donor], _wmap(), env, ground_pct=15.0, smooth_k=1
    )
    assert stats["polarity"] == 1
    assert stats["top_dev_p90"] > CHANNEL_FLAT_DEV_P90
    assert dispatch_concept_channel(stats) == "assemble"


def test_measure_flat_goes_appearance():
    """贴地供体（薄板，偏离 < 阈值）→ appearance。"""
    env = _slab(z0=4, z1=9)
    donor = _slab(z0=8, z1=9)  # 2 体素薄板：top_dev=1 < 阈值
    stats = measure_donor_deviation([donor], _wmap(), env, ground_pct=15.0, smooth_k=1)
    assert stats["top_dev_p90"] < CHANNEL_FLAT_DEV_P90
    assert dispatch_concept_channel(stats) == "appearance"


def test_measure_recess_polarity():
    """下凹供体（带内低水面柱、无高结构）+ 环境带内高结构 → polarity −1 → union。"""
    env = np.concatenate(
        [_slab(z0=4, z1=9)] + [_col(10, y, range(10, 23)) for y in range(32)],
        axis=0,
    )
    donor = np.concatenate(
        [_slab(z0=8, z1=13)] + [_col(10, y, [1, 2, 3]) for y in range(32)],
        axis=0,
    )
    stats = measure_donor_deviation([donor], _wmap(), env, ground_pct=15.0, smooth_k=1)
    # 概念 top_dev q90（低水面柱 ≈2-4）远低于环境带内 e_max（≈16）→ −1
    assert stats["polarity"] == -1
    assert dispatch_concept_channel(stats) == "union"


def test_measure_empty_donor_robust():
    env = _slab()
    stats = measure_donor_deviation(
        [np.zeros((0, 4), dtype=np.int64)], _wmap(), env, ground_pct=15.0, smooth_k=1
    )
    assert stats["n_donor_cols"] >= 1  # 占位行
    assert dispatch_concept_channel(stats) in ("appearance", "assemble", "union")


def test_measure_exclude_z_strips_injected_prior():
    """exclude_z：注入先验（如 RePaint 占板）所在 z 区间的体素不计入统计。"""
    env = _slab(z0=4, z1=9)
    # 供体 = 平地 + 占板 z∈[26,30)（注入先验，带内大量体素）
    donor = np.concatenate(
        [_slab(z0=4, z1=9)] + [_col(10, y, range(26, 30)) for y in range(32)],
        axis=0,
    )
    w = _wmap()
    with_prior = measure_donor_deviation([donor], w, env, ground_pct=15.0, smooth_k=1)
    # 占板把这些柱的 top_dev 拉到 ~21（26−地面5），掀翻统计
    assert with_prior["top_dev_p90"] > 10
    # 剔除占板区间后回到平地口径
    cleaned = measure_donor_deviation(
        [donor], w, env, ground_pct=15.0, smooth_k=1, exclude_z=(26, 30)
    )
    assert cleaned["top_dev_p90"] <= 5.0  # 只剩 slab 自身厚度
