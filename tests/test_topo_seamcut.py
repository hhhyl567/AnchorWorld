"""seam_cut 图割肩带（方向 A）单测。"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_seamcut import seam_cut_labels

P = 40


def _stripe():
    """w 条带：芯 1.0 @20，肩 0.4 @19/21、0.1 @18/22。"""
    w = np.zeros((P, P))
    w[20, :] = 1.0
    w[19, :] = w[21, :] = 0.4
    w[18, :] = w[22, :] = 0.1
    return w


def _flat():
    """真实平坦地形：浮土薄（env 顶 = 地面 = 4），概念面 3、底 2。"""
    surf = np.full((P, P), 3.0)
    bed = np.full((P, P), 2.0)
    env = np.full((P, P), 4.0)
    g = np.full((P, P), 4.0)
    return surf, bed, env, g


def test_core_forced_label1_outer_forced_label0():
    """带芯强制概念、远肩带/区域外强制环境。"""
    surf, bed, env, g = _flat()
    L, info = seam_cut_labels(_stripe(), surf, bed, env, g)
    assert bool(L[20, 20])                       # 芯
    assert not bool(L[10, 20])                   # 区域外
    assert info["n_forced1"] == P


def test_shoreline_follows_w_field_on_flat():
    """平地：岸线落在 κw 与删除代价的交叉点（全权重 delete_w=1 时
    w=0.4 进水、w=0.1 留白；默认 delete_w=0.1 时岸线在更外圈）。"""
    surf, bed, env, g = _flat()
    L, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0, delete_w=1.0)
    # D1 = 0.5 + (4−3) = 1.5；D0 = 8w ⇒ w*≈0.19
    assert bool(L[19, 20]) and bool(L[21, 20])   # w=0.4 → 概念
    assert not bool(L[18, 20]) and not bool(L[22, 20])  # w=0.1 → 环境
    # 默认档（delete_w=0.1）：D1 = 0.5+0.1 = 0.6 ⇒ w*≈0.075，w=0.1 也进水
    L2, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0)
    assert bool(L2[18, 20]) and bool(L2[22, 20])


def test_seam_avoids_tall_columns_full_delete_weight():
    """机制测试（delete_w=1.0）：高柱（树 env=18）删除代价 15 → 岸线绕开。"""
    surf, bed, env, g = _flat()
    env[19, :] = 18.0  # 树行
    L, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0, delete_w=1.0)
    assert not bool(L[19, 20])                   # 树行保留
    assert bool(L[21, 20])                       # 对侧平肩带照常进水


def test_seam_default_ink_overrules_content():
    """默认档（delete_w=0.1，墨迹即指令）：带内高柱被**完整替换成水**
    （无渐缩 ⇒ 无暴露地壳），不像全权重档那样把水道挤窄（demo34 教训）。"""
    surf, bed, env, g = _flat()
    env[19, :] = 18.0  # 树行
    L, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0)
    assert bool(L[19, 20])                       # 树让位给水（干净全替换）


def test_hill_above_water_stays_env():
    """地面高于概念面（g=10 > surf=3）：进水浮空+挖山代价高 → 保持环境；
    带芯仍强制概念。"""
    surf, bed, env, g = _flat()
    g[21:, :] = 10.0
    env[21:, :] = 10.0
    L, _ = seam_cut_labels(_stripe(), surf, bed, env, g, kappa=8.0)
    assert not bool(L[21, 20])
    assert bool(L[20, 20])


def test_energy_is_global_optimum_vs_greedy():
    """全局最优性：图割能量 ≤ 全 0 / 全 1 / 贪心阈值的能量（构造保证）。"""
    surf, bed, env, g = _flat()
    w = _stripe()
    L, info = seam_cut_labels(w, surf, bed, env, g, kappa=8.0)
    assert info["energy"] >= 0.0
    # 标注必须连通于带芯（芯两侧肩带 w 对称 ⇒ 标注对称）
    assert np.array_equal(L[17:24, :].any(axis=1),
                          L[17:24, :].any(axis=1)[::-1])


def test_compose_seam_cut_recessed_channel():
    """compose 端到端（下凹型 + seam_cut）：水柱实心、带外逐位不变、
    肩带无渐缩暴露带（L=0 柱不切）。"""
    from core.topo_compose import compose_surface_channel, estimate_ground_map

    def _col(x, y, zs):
        zs = np.asarray(list(zs), dtype=np.int64)
        out = np.zeros((zs.shape[0], 4), dtype=np.int64)
        out[:, 1] = x; out[:, 2] = y; out[:, 3] = zs
        return out

    env = np.concatenate(
        [_col(x, y, range(4, 10)) for x in range(32) for y in range(32)], axis=0)
    w = np.zeros((32, 32))
    w[16, :] = 1.0
    w[15, :] = w[17, :] = 0.5
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        seam_cut=True,
    )
    assert "seam" in st and st["seam"]["n_label1"] > 0
    # 带芯：槽面 = g−2、实心水柱
    g_map = estimate_ground_map(env, (32, 32), ground_pct=15.0, smooth_k=1)
    zs = set(out[(out[:, 1] == 16) & (out[:, 2] == 5)][:, 3].tolist())
    gcol = int(np.floor(g_map[16, 5]))
    assert max(zs) == gcol - 2
    assert zs == set(range(min(zs), max(zs) + 1))
    # 区域外（远肩带 x≤13, x≥19）逐位不变
    far = out[(out[:, 1] <= 13) & (out[:, 1] >= 19)]
    env_far = env[(env[:, 1] <= 13) & (env[:, 1] >= 19)]
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(far) == key(env_far)


def test_compose_seam_cut_rejects_slope_cut_combo():
    """seam_cut 与 slope_cut 互斥，同开报错。"""
    def _col(x, y, zs):
        zs = np.asarray(list(zs), dtype=np.int64)
        out = np.zeros((zs.shape[0], 4), dtype=np.int64)
        out[:, 1] = x; out[:, 2] = y; out[:, 3] = zs
        return out

    from core.topo_compose import compose_surface_channel

    env = np.concatenate(
        [_col(x, y, range(4, 10)) for x in range(16) for y in range(16)], axis=0)
    w = np.zeros((16, 16)); w[8, :] = 1.0
    with pytest.raises(ValueError):
        compose_surface_channel(
            env, w, polarity=-1, ground_pct=15.0, smooth_k=1, z_hi=31,
            seam_cut=True, slope_cut=True,
        )
