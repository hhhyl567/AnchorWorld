"""twisted SMC（core/smc_twist.py）单测：打分、权重、重采样、边界情形。"""

from __future__ import annotations

import numpy as np
import pytest

from core.smc_twist import (
    dense_band_scores,
    effective_sample_size,
    smc_weights,
    systematic_resample,
)
from core.topo_compose import band_growth_coverage

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _slab(z0=4, z1=9, cols=None):
    if cols is None:
        cols = [(x, y) for x in range(GRID[0]) for y in range(GRID[1])]
    return np.concatenate([_col(x, y, range(z0, z1 + 1)) for x, y in cols], axis=0)


def _occ_from_coords(coords, z_hi=31):
    occ = np.zeros((GRID[0], GRID[1], z_hi + 1), dtype=bool)
    occ[coords[:, 1], coords[:, 2], coords[:, 3]] = True
    return occ


def _wmap(band_x=10):
    w = np.zeros(GRID, dtype=np.float64)
    w[band_x, :] = 1.0
    return w


# ── smc_weights ─────────────────────────────────────────────────────────────


def test_smc_weights_normalized_and_monotone():
    w = smc_weights([0.1, 0.5, 0.3], beta=10.0)
    assert w.sum() == pytest.approx(1.0)
    assert w[1] > w[2] > w[0]  # 得分高权重大
    # beta 越大越尖锐
    w_soft = smc_weights([0.1, 0.5, 0.3], beta=1.0)
    assert w_soft[1] < w[1]


def test_smc_weights_beta_zero_is_uniform():
    w = smc_weights([0.1, 0.9, 0.4], beta=0.0)
    assert np.allclose(w, 1.0 / 3.0)


def test_smc_weights_edge_cases():
    with pytest.raises(ValueError):
        smc_weights([], beta=1.0)
    with pytest.raises(ValueError):
        smc_weights([0.1], beta=-1.0)
    # 全 NaN/−inf → 均匀（无信息时不偏置）
    w = smc_weights([float("nan"), float("nan")], beta=10.0)
    assert np.allclose(w, 0.5)


# ── effective_sample_size ───────────────────────────────────────────────────


def test_ess_bounds():
    assert effective_sample_size([1, 1, 1, 1]) == pytest.approx(4.0)
    assert effective_sample_size([1.0, 0.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert 1.0 < effective_sample_size([0.5, 0.3, 0.15, 0.05]) < 4.0
    with pytest.raises(ValueError):
        effective_sample_size([0.0, 0.0])


# ── systematic_resample ─────────────────────────────────────────────────────


def test_systematic_resample_properties():
    rng = np.random.default_rng(0)
    w = np.array([0.5, 0.25, 0.25, 0.0])
    idx = systematic_resample(w, rng=rng)
    assert idx.shape == (4,)
    assert idx.min() >= 0 and idx.max() <= 3
    assert 3 not in idx  # 零权重必淘汰
    assert 0 in idx      # w≥1/N 至少复制一次


def test_systematic_resample_deterministic_and_counts():
    w = np.array([0.7, 0.1, 0.1, 0.1])
    a = systematic_resample(w, rng=np.random.default_rng(42))
    b = systematic_resample(w, rng=np.random.default_rng(42))
    assert np.array_equal(a, b)  # 同一种子可复现
    # 大权重粒子复制数多
    assert (a == 0).sum() >= 2
    # n 可配
    idx = systematic_resample(w, rng=np.random.default_rng(1), n=10)
    assert idx.shape == (10,)


def test_systematic_resample_uniform():
    idx = systematic_resample(np.full(5, 0.2), rng=np.random.default_rng(7))
    # 均匀权重下每个粒子恰好一次（系统性构造保证）
    assert sorted(idx.tolist()) == [0, 1, 2, 3, 4]


# ── dense_band_scores ───────────────────────────────────────────────────────


def test_dense_band_scores_matches_band_growth_coverage():
    """同一占据下，SMC 打分必须与 band_growth_coverage 完全一致（单调一致性）。"""
    parts = [_slab()]
    for y in range(0, 32, 2):
        parts.append(_col(10, y, range(10, 18)))  # 带内半数柱生长
    cd = np.concatenate(parts, axis=0)
    occ = _occ_from_coords(cd)[None]  # [1,X,Y,Z]
    w = _wmap()
    s = dense_band_scores(
        occ, w, ground_pct=15.0, smooth_k=1, min_growth=8
    )
    m = band_growth_coverage(
        cd,
        w[cd[:, 1], cd[:, 2]],
        grid_shape=GRID,
        ground_pct=15.0,
        smooth_k=1,
        min_growth=8,
    )
    assert s.shape == (1,)
    assert s[0] == pytest.approx(m["coverage"])
    assert 0.0 < s[0] < 1.0


def test_dense_band_scores_orders_particles():
    """带内生长更多的粒子得分更高；空粒子得 0。"""
    flat = _slab()
    grown = np.concatenate(
        [flat] + [_col(10, y, range(10, 20)) for y in range(32)], axis=0
    )
    occ = np.stack([_occ_from_coords(flat), _occ_from_coords(grown), np.zeros((32, 32, 32), bool)])
    s = dense_band_scores(occ, _wmap(), ground_pct=15.0, smooth_k=1, min_growth=8)
    assert s[1] > s[0]
    assert s[2] == 0.0


def test_dense_band_scores_shape_validation():
    with pytest.raises(ValueError):
        dense_band_scores(np.zeros((32, 32, 32), bool), _wmap())
    with pytest.raises(ValueError):
        dense_band_scores(np.zeros((2, 16, 16, 32), bool), _wmap())


# ── 端到端扭转逻辑（无模型，纯数值） ─────────────────────────────────────────


def test_twist_then_resample_keeps_high_score_lineage():
    """模拟 SMC 一步：低分粒子在高 ESS 退化时被高分粒子替换。"""
    scores = np.array([0.05, 0.5, 0.1, 0.45, 0.02, 0.4])
    w = smc_weights(scores, beta=10.0)
    ess = effective_sample_size(w)
    assert ess < 0.5 * len(scores)  # 触发重采样条件
    idx = systematic_resample(w, rng=np.random.default_rng(3))
    survivors = scores[idx]
    # 重采样后平均得分显著提升
    assert survivors.mean() > scores.mean()
    # 最低分粒子（idx 4）被清除
    assert 4 not in idx


# ── lookahead 扭转（值函数 rollout 估计） ────────────────────────────────────


def test_coarse_schedule_merges_pairs():
    from core.smc_twist import coarse_schedule

    pairs = [(1.0, 0.8), (0.8, 0.6), (0.6, 0.4), (0.4, 0.2), (0.2, 0.0)]
    assert coarse_schedule(pairs, 0, 1) == pairs  # divisor=1 恒等
    c2 = coarse_schedule(pairs, 0, 2)
    assert c2 == [(1.0, 0.6), (0.6, 0.2), (0.2, 0.0)]  # 末段不足照常收尾
    assert coarse_schedule(pairs, 2, 2) == [(0.6, 0.2), (0.2, 0.0)]
    assert coarse_schedule(pairs, 5, 2) == []  # 无剩余
    c_big = coarse_schedule(pairs, 1, 99)
    assert c_big == [(0.8, 0.0)]  # 一步走完
    # 终点恒为 0
    assert c2[-1][1] == 0.0 and c_big[-1][1] == 0.0


def test_lookahead_scores_rollout_step_count():
    """mock：验证 rollout 按粗化调度走正确的步数与 (t,t_prev) 序列。"""
    import torch
    from core.smc_twist import coarse_schedule, lookahead_scores

    pairs = [(0.9, 0.7), (0.7, 0.5), (0.5, 0.3), (0.3, 0.1), (0.1, 0.0)]
    coarse = coarse_schedule(pairs, 1, 2)  # [(0.7,0.3),(0.3,0.0)]
    calls = []

    def roll_step(zr, t, t_prev):
        calls.append((t, t_prev))
        return zr - (t - t_prev)

    z = torch.zeros(4, 3)
    s = lookahead_scores(
        z, coarse, roll_step=roll_step, score_fn=lambda zr: np.ones(4) * 0.5,
        samples=1,
    )
    assert calls == [(0.7, 0.3), (0.3, 0.0)]
    assert np.allclose(s, 0.5)


def test_lookahead_scores_averages_samples():
    """mock：M 次 rollout 的得分取均值；score_fn 依调用序返回不同值。"""
    import torch
    from core.smc_twist import lookahead_scores

    returns = [np.array([0.2, 0.8]), np.array([0.4, 0.6])]
    seen = {"i": 0}

    def score_fn(zr):
        v = returns[seen["i"] % len(returns)]
        seen["i"] += 1
        return v

    z = torch.zeros(2, 3)
    s = lookahead_scores(
        z, [(0.5, 0.0)], roll_step=lambda zr, t, tp: zr,
        score_fn=score_fn, samples=2, jitter=0.1, seed=7,
    )
    assert seen["i"] == 2  # M=2 次 rollout 各打分一次
    assert np.allclose(s, [0.3, 0.7])  # 均值


def test_lookahead_scores_jitter_only_when_samples_gt1():
    """samples=1 是纯轨迹延续（无扰动）；samples=2 两次起点不同（独立噪声）。"""
    import torch
    from core.smc_twist import lookahead_scores

    starts = []

    def roll_step(zr, t, t_prev):
        starts.append(zr.detach().cpu().clone())
        return zr

    z = torch.ones(3, 4)
    lookahead_scores(
        z, [(0.5, 0.0)], roll_step=roll_step,
        score_fn=lambda zr: np.zeros(3), samples=1, jitter=0.5, seed=3,
    )
    assert torch.allclose(starts[0], z)  # M=1 无扰动
    starts.clear()
    lookahead_scores(
        z, [(0.5, 0.0)], roll_step=roll_step,
        score_fn=lambda zr: np.zeros(3), samples=2, jitter=0.5, seed=3,
    )
    assert not torch.allclose(starts[0], starts[1])  # M=2 独立扰动


def test_lookahead_scores_empty_coarse_scores_current_state():
    import torch
    from core.smc_twist import lookahead_scores

    z = torch.zeros(3, 2)
    s = lookahead_scores(
        z, [], roll_step=lambda zr, t, tp: zr,
        score_fn=lambda zr: np.array([0.1, 0.2, 0.3]), samples=1,
    )
    assert np.allclose(s, [0.1, 0.2, 0.3])


def test_lookahead_values_drive_weights():
    """端到端数值模拟：即时得分低但 lookahead 值高的粒子应拿到更高权重
    （晚熟血统不被 myopic twist 误杀的核心性质）。"""
    import torch
    from core.smc_twist import lookahead_scores, smc_weights

    # 粒子 0：myopic 低（0.17）但 rollout 终局高（0.41）
    # 粒子 1：myopic 高（0.36）但 rollout 终局持平（0.36）
    imm = np.array([0.17, 0.36])
    finals = np.array([0.41, 0.36])
    z = torch.zeros(2, 2)
    look = lookahead_scores(
        z, [(0.6, 0.0)], roll_step=lambda zr, t, tp: zr,
        score_fn=lambda zr: finals, samples=1,
    )
    w_myopic = smc_weights(imm, beta=30.0)
    w_look = smc_weights(look, beta=30.0)
    assert w_myopic[1] > w_myopic[0]   # myopic 偏好粒子 1
    assert w_look[0] > w_look[1]       # lookahead 纠正为偏好粒子 0


# ── band_continuity_ratio（连续性指标）与复合得分 ────────────────────────────


def _pw(band_x=10):
    w = np.zeros(GRID, dtype=np.float64)
    w[band_x, :] = 1.0  # 带 = x==10 整列（32 柱）
    return w


def test_band_continuity_distinguishes_scattered_from_contiguous():
    from core.topo_compose import band_continuity_ratio

    pw = _pw()
    # 孤立柱（偶数 y）vs 一段连柱（y=0..19）：连续性必须严格区分
    scattered = np.concatenate([_col(10, y, [4]) for y in range(0, 32, 2)], axis=0)
    contiguous = np.concatenate([_col(10, y, [4]) for y in range(20)], axis=0)
    ms = band_continuity_ratio(scattered, pw)
    mc = band_continuity_ratio(contiguous, pw)
    assert ms["n_band_cols"] == 32 and mc["n_band_cols"] == 32
    assert ms["n_occ_band_cols"] == 16 and mc["n_occ_band_cols"] == 20
    assert ms["cont_ratio"] < mc["cont_ratio"]
    assert mc["largest_comp"] == 20
    assert mc["cont_ratio"] == pytest.approx(20 / 32)


def test_band_continuity_full_and_empty_band():
    from core.topo_compose import band_continuity_ratio

    pw = _pw()
    full = np.concatenate([_col(10, y, [4]) for y in range(32)], axis=0)
    m_full = band_continuity_ratio(full, pw)
    assert m_full["cont_ratio"] == pytest.approx(1.0)
    assert m_full["largest_hole"] == 0
    m_empty = band_continuity_ratio(np.zeros((0, 4), dtype=np.int64), pw)
    assert m_empty["cont_ratio"] == 0.0
    assert m_empty["largest_hole"] == 32  # 整带是一个空洞
    # 空带（无带柱）
    m_noband = band_continuity_ratio(full, np.zeros(GRID))
    assert m_noband["cont_ratio"] == 0.0 and m_noband["n_band_cols"] == 0


def test_band_continuity_hole_metric():
    from core.topo_compose import band_continuity_ratio

    pw = _pw()
    # 带内 y=10..15 连续 6 柱空洞
    cols = [y for y in range(32) if not (10 <= y <= 15)]
    cd = np.concatenate([_col(10, y, [4]) for y in cols], axis=0)
    m = band_continuity_ratio(cd, pw)
    assert m["largest_hole"] == 6
    assert m["occ_frac"] == pytest.approx(26 / 32)


def test_band_continuity_accepts_occ_grid():
    from core.topo_compose import band_continuity_ratio

    pw = _pw()
    occ = np.zeros(GRID, dtype=bool)
    occ[10, :20] = True
    m = band_continuity_ratio(occ, pw)
    assert m["largest_comp"] == 20 and m["cont_ratio"] == pytest.approx(20 / 32)


def test_dense_band_scores_composite_single_source():
    """λ>0 时连续粒子得分高于散斑粒子（同生长覆盖）；λ=0 退化为纯生长。"""
    pw = _pw()
    flat = _slab()
    # 两个粒子：带内都有 16 柱生长柱体（h≥8）——一个连续 y0..15，一个散在偶数 y
    def grown(ys):
        parts = [flat]
        for y in ys:
            parts.append(_col(10, y, range(10, 18)))
        return np.concatenate(parts, axis=0)

    cont = _occ_from_coords(grown(range(16)))[None]
    scat = _occ_from_coords(grown(range(0, 32, 2)))[None]
    occ = np.concatenate([cont, scat], axis=0)
    s0 = dense_band_scores(occ, pw, ground_pct=15.0, smooth_k=1, min_growth=8, cont_weight=0.0)
    assert s0[0] == pytest.approx(s0[1])  # 生长覆盖相同
    s5 = dense_band_scores(occ, pw, ground_pct=15.0, smooth_k=1, min_growth=8, cont_weight=0.5)
    assert s5[0] > s5[1]  # 复合得分区分连续性
    # λ 单调：λ 越大差距越大
    s3 = dense_band_scores(occ, pw, ground_pct=15.0, smooth_k=1, min_growth=8, cont_weight=0.3)
    assert (s5[0] - s5[1]) > (s3[0] - s3[1]) > 0
    with pytest.raises(ValueError):
        dense_band_scores(occ, pw, cont_weight=1.5)
