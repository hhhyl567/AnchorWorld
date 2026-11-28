"""topo_compose 合成数据单测（v9 几何双世界复合）。

覆盖：
- 平地环境 + 抬高概念：带内升高、带外严格不变、w 渐变单调过渡、柱无悬空；
- 下凹概念：带内出现低于环境地面的体素、柱顶低于地面时不填充；
- 多概念顺序复合、空列/多空列鲁棒性。
"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import W_EPS, compose_geometry, estimate_ground_map

GRID = (32, 32)
Z_HI = 31


def _column(x, y, zs):
    """Build [n,4] coords for one planar column."""
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _slab_grid(cols, z0=4, z1=9):
    """Full rectangular slab [z0..z1] at every column in ``cols`` ((x,y) list)."""
    return np.concatenate([_column(x, y, range(z0, z1 + 1)) for x, y in cols], axis=0)


def _col_set(coords, x, y):
    sel = (coords[:, 1] == x) & (coords[:, 2] == y)
    return set(coords[sel, 3].tolist())


def _all_cols(grid=GRID):
    return [(x, y) for x in range(grid[0]) for y in range(grid[1])]


def _w_zero(coords):
    return np.zeros(coords.shape[0], dtype=np.float64)


# ── estimate_ground_map ──────────────────────────────────────────────────────


def test_ground_map_flat_slab():
    env = _slab_grid(_all_cols(), z0=4, z1=9)  # 6 occupied z per column
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    # "lower" rank: floor(0.15 * 5) = 0 → z = 4 everywhere
    assert g.shape == GRID
    assert np.allclose(g, 4.0)


def test_ground_map_empty_columns_filled_and_smoothed():
    cols = [(x, y) for x in range(8) for y in range(8) if (x, y) != (3, 3)]
    env = _slab_grid(cols, z0=10, z1=13)
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    # Empty columns take the global default (median of valid = 10).
    assert np.isfinite(g).all()
    assert g[3, 3] == pytest.approx(10.0)
    # Smoothing keeps a fully-covered region at its level.
    g_s = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=5)
    assert g_s[0, 0] == pytest.approx(10.0, abs=0.5)


def test_ground_map_rejects_bad_args():
    with pytest.raises(ValueError):
        estimate_ground_map(np.zeros((0, 4), dtype=np.int64), GRID, ground_pct=0.0)
    with pytest.raises(ValueError):
        estimate_ground_map(np.zeros((3, 3), dtype=np.int64), GRID)


# ── estimate_ground_map_pmf ──────────────────────────────────────────────────

from core.topo_compose import estimate_ground_map_pmf  # noqa: E402


def test_pmf_matches_pct_on_clean_flat_world():
    """平地密实世界：PMF 与百分位法一致（无可削对象）。"""
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    g_pct = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    g_pmf = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1)
    np.testing.assert_allclose(g_pmf, g_pct, atol=1e-9)


def test_pmf_pulls_down_floating_island():
    """悬空柱（柱底远高于邻域地面）被 PMF 压回地面；百分位法无能为力。"""
    cols = [(x, y) for x in range(GRID[0]) for y in range(GRID[1]) if (x, y) != (16, 16)]
    env = _slab_grid(cols, z0=4, z1=9)
    floater = _column(16, 16, range(20, 25))  # 该柱只有 z=20..24（真悬空）
    env = np.concatenate([env, floater], axis=0)
    g_pct = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    assert g_pct[16, 16] == pytest.approx(20.0)  # 百分位法把岛底当地面
    g_pmf = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1)
    assert g_pmf[16, 16] == pytest.approx(4.0, abs=1e-9)
    assert g_pmf[0, 0] == pytest.approx(4.0, abs=1e-9)  # 正常柱不受影响


def test_pmf_preserves_smooth_slope():
    """真实缓坡（1 体素/4 柱的阶梯坡）在坡度阈值内应整体保留。"""
    cols = []
    for x in range(GRID[0]):
        for y in range(GRID[1]):
            z0 = 4 + x // 4
            cols.append(_column(x, y, range(z0, z0 + 4)))
    env = np.concatenate(cols, axis=0)
    g = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1)
    for x in (0, 8, 16, 24, 31):
        assert g[x, 0] == pytest.approx(4 + x // 4, abs=1.0)


def test_pmf_wide_island_needs_wide_window():
    """宽于最大窗口的「岛」不被削（窗口语义上界）——收窄判定符合 PMF 定义。"""
    island = [(x, y) for x in range(10, 26) for y in range(10, 26)]
    ground_cols = [(x, y) for x in range(GRID[0]) for y in range(GRID[1])
                   if (x, y) not in set(island)]
    env = _slab_grid(ground_cols, z0=4, z1=9)
    env = np.concatenate(
        [env] + [_column(x, y, range(20, 24)) for x, y in island], axis=0)
    g_small = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1,
                                      windows=(3, 7), dh0=1.0, dh_slope=0.0)
    assert g_small[18, 18] > 10.0  # 窗口太小吃不掉 16×16 高台
    g_big = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1,
                                    windows=(3, 7, 31), dh0=1.0, dh_slope=0.0)
    assert g_big[18, 18] == pytest.approx(4.0, abs=1.5)  # 大窗口削回地面


def test_pmf_empty_input_and_empty_columns():
    g = estimate_ground_map_pmf(np.zeros((0, 4), dtype=np.int64), GRID)
    assert np.allclose(g, 0.0)
    cols = [(x, y) for x in range(8) for y in range(8) if (x, y) != (3, 3)]
    env = _slab_grid(cols, z0=10, z1=13)
    g = estimate_ground_map_pmf(env, GRID, base_pct=15.0, smooth_k=1)
    assert np.isfinite(g).all()
    assert g[3, 3] == pytest.approx(10.0, abs=1.0)  # 空列最近邻填补


def test_ground_method_dispatch():
    """set_ground_method 全局开关：pmf/pct 分发正确，非法值报错，默认不变。"""
    from core.topo_compose import set_ground_method

    cols = [(x, y) for x in range(GRID[0]) for y in range(GRID[1]) if (x, y) != (16, 16)]
    env = _slab_grid(cols, z0=4, z1=9)
    env = np.concatenate([env, _column(16, 16, range(20, 25))], axis=0)
    try:
        set_ground_method("pmf")
        assert estimate_ground_map(env, GRID, ground_pct=15.0,
                                   smooth_k=1)[16, 16] == pytest.approx(4.0)
        set_ground_method("pct")
        assert estimate_ground_map(env, GRID, ground_pct=15.0,
                                   smooth_k=1)[16, 16] == pytest.approx(20.0)
    finally:
        set_ground_method("pct")
    with pytest.raises(ValueError):
        set_ground_method("xxx")
    with pytest.raises(ValueError):
        estimate_ground_map(env, GRID, method="xxx")


# ── 抬高概念（墙型） ─────────────────────────────────────────────────────────


def _wall_setup(band_cols):
    """Flat env slab + concept world whose band columns carry a tall pillar."""
    env = _slab_grid(_all_cols(), z0=4, z1=9)  # g_env = 4
    parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for x, y in band_cols:
        parts.append(_column(x, y, range(10, 20)))  # pillar z=10..19
    con = np.concatenate(parts, axis=0)
    # concept band column: 16 occupied z=4..19 → p15 rank floor(.15*15)=2 → g_con=6,
    # h_max = 19-6 = 13
    return env, con


def test_raised_concept_grows_inside_band_and_leaves_outside_untouched():
    band = [(10, y) for y in range(32)]
    env, con = _wall_setup(band)
    w_env = np.zeros(env.shape[0])
    w_env[(env[:, 1] == 10)] = 1.0
    w_con = np.zeros(con.shape[0])
    w_con[(con[:, 1] == 10)] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    # 带外严格不变
    outside = out[out[:, 1] != 10]
    env_out = env[env[:, 1] != 10]
    key_of = lambda a: a[:, 1] * (GRID[1] * (Z_HI + 1)) + a[:, 2] * (Z_HI + 1) + a[:, 3]
    assert np.array_equal(np.unique(key_of(outside)), np.unique(key_of(env_out)))
    # 带内升高：远超环境 slab 顶
    band_z = _col_set(out, 10, 5)
    assert max(band_z) > 9
    # 柱内无悬空：从柱底到柱顶连续
    assert band_z == set(range(min(band_z), max(band_z) + 1))


def test_weight_gradient_grows_monotonically():
    # 每列一个 w 等级：0, 0.25, 0.5, 0.75, 1.0 → 柱顶单调不减。
    # 环境用单层地面（e_max=0），把「环境从顶部让位」与「概念从地面生长」
    # 解耦，单独验证概念生长的单调性（两者叠加时表面=max(两者)，见文档）。
    band = [(10 + i, 5) for i in range(5)]
    env = _slab_grid(_all_cols(), z0=4, z1=4)  # 单层地面, g_env=4, e_max=0
    parts = [_slab_grid(_all_cols(), z0=4, z1=4)]
    for x, y in band:
        parts.append(_column(x, y, range(5, 18)))  # 柱 z=4..17, g_con=5, h_max=12
    con = np.concatenate(parts, axis=0)
    levels = [0.0, 0.25, 0.5, 0.75, 1.0]
    w_env = np.zeros(env.shape[0])
    w_con = np.zeros(con.shape[0])
    for (x, _y), lv in zip(band, levels):
        w_env[(env[:, 1] == x) & (env[:, 2] == 5)] = lv
        w_con[(con[:, 1] == x) & (con[:, 2] == 5)] = lv
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    tops = [max(_col_set(out, x, 5)) for x, _ in band]
    assert all(a < b for a, b in zip(tops, tops[1:])), tops
    assert tops[0] == 4  # w=0：保持环境地面
    # 每个 w>0 的柱实心（fill）
    for (x, _), lv in zip(band, levels):
        if lv > 0:
            zs = _col_set(out, x, 5)
            assert zs == set(range(min(zs), max(zs) + 1))


def test_env_recession_monotonic_in_w():
    # 环境让位单调：w 越大，环境柱保留的顶部越低。
    # 概念用单层地面（h_max=0：只激活该柱、不长高）以隔离纯让位。
    env_parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        env_parts.append(_column(10, y, range(10, 20)))  # 环境带内高结构
    env = np.concatenate(env_parts, axis=0)
    con = _slab_grid(_all_cols(), z0=4, z1=4)  # 单层概念地面
    tops = []
    for lv in (0.0, 0.25, 0.5, 0.75, 1.0):
        w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = lv
        w_con = np.zeros(con.shape[0]); w_con[con[:, 1] == 10] = lv
        out = compose_geometry(
            env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
            fill=False, z_lo=0, z_hi=Z_HI,
        )
        tops.append(max(_col_set(out, 10, 5)))
    assert all(a >= b for a, b in zip(tops, tops[1:])), tops
    assert tops[0] == 19  # w=0 不动
    assert tops[-1] < tops[0]


def test_environment_yields_to_concept_inside_band():
    # 环境在带内有高结构（树）：w=1 时地表以上被移除，只剩地壳 e<=0
    band = [(10, 5)]
    env_parts = [_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 18))]
    env = np.concatenate(env_parts, axis=0)
    con = _slab_grid(_all_cols(), z0=4, z1=9)
    w_env = np.zeros(env.shape[0])
    w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    w_con = np.zeros(con.shape[0])
    w_con[(con[:, 1] == 10) & (con[:, 2] == 5)] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=5,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    zs = _col_set(out, 10, 5)
    assert max(zs) <= 9  # 环境的 z=10..17 已让位，概念柱顶回到 slab 顶
    assert 17 not in zs
    assert min(zs) == 4  # 地壳保留


# ── 下凹概念（河/沟渠型） ────────────────────────────────────────────────────


def test_recessed_concept_digs_below_env_ground():
    # 概念世界：带内柱有深入地床（z=2..3 低于常规 slab 底 4）。
    # 带内柱 12 体素 z=2..13 → g_con 为低百分位 → h<0 体素按 w 保留并放到 g_env 之下。
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    parts = [_slab_grid(_all_cols(), z0=4, z1=13)]
    band = [(10, 5)]
    for x, y in band:
        parts.append(_column(x, y, [2, 3]))  # 深床
    con = np.concatenate(parts, axis=0)
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    w_con = np.zeros(con.shape[0]); w_con[(con[:, 1] == 10) & (con[:, 2] == 5)] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    band_z = _col_set(out, 10, 5)
    out_z = _col_set(out, 11, 5)
    assert min(band_z) < min(out_z)  # 带内下凹
    assert min(band_z) < 4           # 低于环境 slab 底


def test_channel_column_below_ground_is_not_filled():
    # 概念带内柱整体低于其（被平滑抬高的）地面 → 只下挖，不触发实心填充。
    env = _slab_grid(_all_cols(), z0=8, z1=13)  # g_env = 8
    # 概念：常规柱 slab z=8..13（g=8）；带内单柱只有 z=2,3,4。
    # smooth_k=3 时带内 g_con ≈ (2 + 8*8)/9 ≈ 7.3 → 全部 h<0。
    parts = [_slab_grid(_all_cols(), z0=8, z1=13)]
    band = [(10, 5)]
    for x, y in band:
        # 移除该柱 slab，替换为低柱
        pass
    base = parts[0]
    keep = ~((base[:, 1] == 10) & (base[:, 2] == 5))
    con = np.concatenate([base[keep], _column(10, 5, [2, 3, 4])], axis=0)
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    w_con = np.zeros(con.shape[0]); w_con[(con[:, 1] == 10) & (con[:, 2] == 5)] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=3,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    zs = _col_set(out, 10, 5)
    # 环境地壳 e<=0 保留（z=8）；概念体素放到 g_env 之下；没有填充把 8 以上填实
    assert max(zs) <= 8
    assert min(zs) < 8
    assert not any(z > 8 for z in zs)


# ── 鲁棒性 ───────────────────────────────────────────────────────────────────


def test_empty_concept_columns_contribute_nothing():
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    con = _column(5, 5, range(4, 10))  # 只有一个柱的概念世界
    w_env = np.ones(env.shape[0])
    w_con = np.ones(con.shape[0])
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    assert out.shape[0] > 0
    # 概念柱 w=1：环境柱 (5,5) 让位后概念 slab 按默认地面对齐放回
    assert len(_col_set(out, 5, 5)) > 0
    # 概念空柱处环境不让位（无洞）：其他柱保持环境原样
    assert _col_set(out, 7, 7) == set(range(4, 10))


def test_empty_env_columns_filled_by_default_ground():
    # 环境在带内无体素（空列）→ g_env 用全局默认，概念仍能生长。
    cols = [(x, y) for x in range(32) for y in range(32) if not (x == 10 and y == 5)]
    env = _slab_grid(cols, z0=4, z1=9)
    con = _slab_grid(_all_cols(), z0=4, z1=15)
    w_env = np.zeros(env.shape[0])
    w_con = np.ones(con.shape[0])
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    zs = _col_set(out, 10, 5)
    assert len(zs) > 0  # 空列被概念占据
    assert zs == set(range(min(zs), max(zs) + 1))  # 实心


def test_both_empty_returns_empty():
    out = compose_geometry(
        np.zeros((0, 4), dtype=np.int64),
        np.zeros((0, 4), dtype=np.int64),
        np.zeros(0),
        np.zeros(0),
        grid_shape=GRID,
    )
    assert out.shape == (0, 4)


def test_sequential_compose_two_concepts():
    # 两类顺序复合：第二类以后者为环境基准再复合，两类带都生效。
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    band_a = [(10, y) for y in range(32)]
    band_b = [(20, y) for y in range(32)]
    con_a_parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for x, y in band_a:
        con_a_parts.append(_column(x, y, range(10, 16)))
    con_a = np.concatenate(con_a_parts, axis=0)
    con_b_parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for x, y in band_b:
        con_b_parts.append(_column(x, y, range(10, 18)))
    con_b = np.concatenate(con_b_parts, axis=0)

    cur = env
    for con, bx in ((con_a, 10), (con_b, 20)):
        w_cur = np.zeros(cur.shape[0])
        w_con = np.zeros(con.shape[0])
        w_cur[cur[:, 1] == bx] = 1.0
        w_con[con[:, 1] == bx] = 1.0
        cur = compose_geometry(
            cur, con, w_cur, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
            fill=True, z_lo=0, z_hi=Z_HI,
        )
    assert max(_col_set(cur, 10, 5)) > 9
    assert max(_col_set(cur, 20, 5)) > 9
    assert max(_col_set(cur, 15, 5)) == 9  # 两带之间不变


def test_z_clamped_to_world():
    env = _slab_grid(_all_cols(), z0=4, z1=9)
    parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        parts.append(_column(10, y, range(10, 31)))
    con = np.concatenate(parts, axis=0)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    w_con = np.zeros(con.shape[0]); w_con[con[:, 1] == 10] = 1.0
    out = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=1,
        fill=True, z_lo=0, z_hi=Z_HI,
    )
    assert out[:, 3].max() <= Z_HI
    assert out[:, 3].min() >= 0


def test_weight_length_mismatch_raises():
    env = _slab_grid([(0, 0)], z0=4, z1=9)
    con = _slab_grid([(0, 0)], z0=4, z1=9)
    with pytest.raises(ValueError):
        compose_geometry(
            env, con, np.zeros(3), np.zeros(con.shape[0]), grid_shape=GRID
        )


# ── band_growth_coverage（概念 SS 通用质量指标） ─────────────────────────────


def test_band_growth_coverage_basic():
    from core.topo_compose import band_growth_coverage

    env_like = _slab_grid(_all_cols(), z0=4, z1=9)  # 无生长（h_max=5）
    w = np.zeros(env_like.shape[0])
    w[env_like[:, 1] == 10] = 1.0  # 带 = x==10
    m = band_growth_coverage(
        env_like, w, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=8
    )
    assert m["n_band_cols"] == 32
    assert m["coverage"] == 0.0  # 平地无生长

    # 带内半数柱加柱体 → coverage 0.5
    parts = [env_like]
    grown_cols = [(10, y) for y in range(0, 32, 2)]
    for x, y in grown_cols:
        parts.append(_column(x, y, range(10, 16)))  # h_max = 10 ≥ 8
    cd = np.concatenate(parts, axis=0)
    w2 = np.zeros(cd.shape[0])
    w2[cd[:, 1] == 10] = 1.0
    m2 = band_growth_coverage(
        cd, w2, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=8
    )
    assert m2["n_grown"] == 16
    assert m2["coverage"] == pytest.approx(0.5)
    # 阈值升高 → 覆盖率单调不增
    m3 = band_growth_coverage(
        cd, w2, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=20
    )
    assert m3["coverage"] == 0.0


def test_band_growth_coverage_ignores_offband_growth():
    from core.topo_compose import band_growth_coverage

    parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        parts.append(_column(20, y, range(10, 25)))  # 带外（w=0）高柱
    cd = np.concatenate(parts, axis=0)
    w = np.zeros(cd.shape[0])
    w[cd[:, 1] == 10] = 1.0  # 带在 x==10，高柱在 x==20
    m = band_growth_coverage(
        cd, w, grid_shape=GRID, ground_pct=15.0, smooth_k=1, min_growth=8
    )
    assert m["coverage"] == 0.0  # 带外生长不计入


def test_band_growth_coverage_empty():
    from core.topo_compose import band_growth_coverage

    m = band_growth_coverage(
        np.zeros((0, 4), dtype=np.int64), np.zeros(0), grid_shape=GRID
    )
    assert m["coverage"] == 0.0 and m["n_band_cols"] == 0


def test_max_dig_caps_concept_roots():
    # 概念柱有深入地底的根（h<0 很深）：max_dig 把放置深度封在 g_env−max_dig。
    env = _slab_grid(_all_cols(), z0=10, z1=15)  # g_env = 10
    base = _slab_grid(_all_cols(), z0=10, z1=15)
    keep = ~((base[:, 1] == 10) & (base[:, 2] == 5))
    # 带内柱：slab + 深根 z=2..9（g_con 被平滑拉高 → 根全部 h<0）
    con = np.concatenate([base[keep], _column(10, 5, range(2, 16))], axis=0)
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    w_con = np.zeros(con.shape[0]); w_con[(con[:, 1] == 10) & (con[:, 2] == 5)] = 1.0
    out_none = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=3,
        fill=True, max_dig=None, z_lo=0, z_hi=Z_HI,
    )
    out_cap = compose_geometry(
        env, con, w_env, w_con, grid_shape=GRID, ground_pct=15.0, smooth_k=3,
        fill=True, max_dig=2.0, z_lo=0, z_hi=Z_HI,
    )
    zs_none = _col_set(out_none, 10, 5)
    zs_cap = _col_set(out_cap, 10, 5)
    assert min(zs_none) < min(zs_cap)          # 不限时根更深
    assert min(zs_cap) >= 10 - 2               # 封顶在 g_env−max_dig（平滑后 g_env≥10）
    assert max(zs_cap) == max(zs_none)         # 封顶不影响向上生长


# ── compose_geometry_union（多供体并集复合） ────────────────────────────────


def test_union_complementary_donors_cover_band():
    """两个供体各长半数带内柱 → 并集全覆盖，无空洞。"""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    # 供体 A：平地 + 偶数 y 柱体；供体 B：平地 + 奇数 y 柱体
    da = [_slab_grid(_all_cols(), z0=4, z1=9)] + [
        _column(10, y, range(10, 16)) for y in range(0, 32, 2)
    ]
    db = [_slab_grid(_all_cols(), z0=4, z1=9)] + [
        _column(10, y, range(10, 16)) for y in range(1, 32, 2)
    ]
    da, db = np.concatenate(da), np.concatenate(db)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = np.zeros(da.shape[0]); wa[da[:, 1] == 10] = 1.0
    wb = np.zeros(db.shape[0]); wb[db[:, 1] == 10] = 1.0
    out, donor = compose_geometry_union(
        env, [da, db], w_env, [wa, wb],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
    )
    for y in range(32):
        zs = _col_set(out, 10, y)
        assert max(zs) > 9  # 每个带内柱都有墙
    # 供体交替：偶数柱 = A(0)，奇数柱 = B(1)
    assert donor[10, 0] == 0 and donor[10, 1] == 1
    assert (donor[10, :] >= 0).all()


def test_union_selects_tallest_donor():
    """同柱多供体：取生长高度最高者。"""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    da = np.concatenate([_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 13))])
    db = np.concatenate([_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 18))])
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    wa = np.zeros(da.shape[0]); wa[(da[:, 1] == 10) & (da[:, 2] == 5)] = 1.0
    wb = np.zeros(db.shape[0]); wb[(db[:, 1] == 10) & (db[:, 2] == 5)] = 1.0
    out, donor = compose_geometry_union(
        env, [da, db], w_env, [wa, wb],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
    )
    assert donor[10, 5] == 1  # 选了更高的 B
    zs = _col_set(out, 10, 5)
    # B 柱：g_con(4..17 共14值, p15→5), h_max=12 → z' 顶 = 4+12=16
    assert max(zs) == 16
    assert zs == set(range(min(zs), max(zs) + 1))  # fill 实心


def test_union_empty_donor_column_keeps_env():
    """无供体的带内柱：环境不让位（无洞）。"""
    from core.topo_compose import compose_geometry_union

    env = np.concatenate(
        [_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 18))]
    )
    da = _slab_grid(_all_cols(), z0=4, z1=9)  # 供体全是平地（无生长）
    w_env = np.ones(env.shape[0])
    wa = np.ones(da.shape[0])
    out, donor = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="max_height",
    )
    # 供体在 (10,5) 只有平地 slab（h_max=5，无高于 slab 的生长但仍有保留体素）
    # —— 语义：供体存在即让位替换；完全一致于单供体 compose_geometry
    out_single = compose_geometry(
        env, da, w_env, wa,
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
    )
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(out) == key(out_single)  # K=1 与单供体逐点一致


def test_union_truly_empty_donor_column_preserves_env():
    """供体在某柱完全无体素 → 环境原样保留（空洞如实、环境不损）。"""
    from core.topo_compose import compose_geometry_union

    env = np.concatenate(
        [_slab_grid(_all_cols(), z0=4, z1=9), _column(10, 5, range(10, 18))]
    )
    # 供体在 (10,5) 无体素
    da = _slab_grid([(x, y) for x, y in _all_cols() if (x, y) != (10, 5)], z0=4, z1=9)
    w_env = np.ones(env.shape[0])
    wa = np.ones(da.shape[0])
    out, donor = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
    )
    assert donor[10, 5] == -1
    assert _col_set(out, 10, 5) == set(range(4, 18))  # 环境柱完整保留（含高结构）


def test_union_respects_max_dig_and_clamp():
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=10, z1=15)
    base = _slab_grid(_all_cols(), z0=10, z1=15)
    keep = ~((base[:, 1] == 10) & (base[:, 2] == 5))
    da = np.concatenate([base[keep], _column(10, 5, range(2, 16))], axis=0)  # 深根柱
    db = _slab_grid(_all_cols(), z0=10, z1=15)
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 10) & (env[:, 2] == 5)] = 1.0
    wa = np.zeros(da.shape[0]); wa[(da[:, 1] == 10) & (da[:, 2] == 5)] = 1.0
    wb = np.zeros(db.shape[0]); wb[(db[:, 1] == 10) & (db[:, 2] == 5)] = 1.0
    out, _ = compose_geometry_union(
        env, [da, db], w_env, [wa, wb],
        grid_shape=GRID, ground_pct=15.0, smooth_k=3, fill=True, max_dig=2.0,
        z_lo=0, z_hi=Z_HI,
    )
    zs = _col_set(out, 10, 5)
    assert min(zs) >= 10 - 2  # max_dig 封顶
    assert out[:, 3].max() <= Z_HI


def test_union_requires_donors():
    from core.topo_compose import compose_geometry_union

    env = _slab_grid([(0, 0)], z0=4, z1=9)
    with pytest.raises(ValueError):
        compose_geometry_union(env, [], np.zeros(6), [], grid_shape=GRID)


# ── union 供体选择：polarity（环境参照尾部 q90） vs max_height ──────────────


def _raised_setup():
    """抬高型：环境平地 slab，供体带内柱带柱体。"""
    env = _slab_grid(_all_cols(), z0=4, z1=9)  # e_max = 5
    da = np.concatenate(
        [_slab_grid(_all_cols(), z0=4, z1=9)]
        + [_column(10, y, range(10, 16)) for y in range(32)]
    )
    db = np.concatenate(
        [_slab_grid(_all_cols(), z0=4, z1=9)]
        + [_column(10, y, range(10, 19)) for y in range(32)]
    )
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = np.ones(da.shape[0]) * (da[:, 1] == 10)
    wb = np.ones(db.shape[0]) * (db[:, 1] == 10)
    return env, [da, db], w_env, [wa, wb]


def _recess_setup(with_spike=False):
    """下凹型：环境带内为高结构；供体带内柱为水面柱（低柱面）。

    donor A：水面柱 z=[3..7]（top_dev=4，柱面较高）；
    donor B：水面柱 z=[1,2,3]（top_dev=2，柱面更低 → 应中选）；
    （with_spike）donor C：同 B，但 (10,7) 有尖顶杂柱 z=[1,2,3,20,21,22]；
    另 (10,20) 三供体都只长高柱（top_dev=12 > q95 → 全不合格 → 留空）。
    """
    env_parts = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        if y != 20:
            env_parts.append(_column(10, y, range(10, 23)))  # 带内环境高结构
    env = np.concatenate(env_parts, axis=0)

    def _donor(chan, spike_col=None):
        parts = [_slab_grid(_all_cols(), z0=8, z1=13)]
        for y in range(32):
            if y == 20:
                parts.append(_column(10, 20, range(8, 23)))  # 只长高的柱
            elif spike_col is not None and y == spike_col:
                parts.append(_column(10, y, [1, 2, 3, 20, 21, 22]))  # 杂柱
            else:
                parts.append(_column(10, y, chan))
        return np.concatenate(parts, axis=0)

    da = _donor([3, 4, 5, 6, 7])
    db = _donor([1, 2, 3])
    donors = [da, db]
    if with_spike:
        donors.append(_donor([1, 2, 3], spike_col=7))
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    w_ds = [(d[:, 1] == 10).astype(np.float64) for d in donors]
    return env, donors, w_env, w_ds


def test_polarity_raised_class_equals_max_height():
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _raised_setup()
    kw = dict(grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI)
    out_p, dm_p = compose_geometry_union(env, donors, w_env, w_ds, select="polarity", **kw)
    out_m, dm_m = compose_geometry_union(env, donors, w_env, w_ds, select="max_height", **kw)
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(out_p) == key(out_m)      # 抬高型：polarity 与 max_height 逐点一致
    assert np.array_equal(dm_p, dm_m)
    assert (dm_p[10, :] == 1).all()      # 全部选中更高的 donor B


def test_polarity_recess_class_picks_lowest_surface():
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _recess_setup()
    out, dm = compose_geometry_union(
        env, donors, w_env, w_ds,
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="polarity",
    )
    # 沟渠柱选中柱面更低者：A 的柱内 p15 地面在沟床上方（top_dev=9，
    # 放置柱面 g_env+9），B 的床更低把 p15 拉得更低（top_dev=11，柱面
    # g_env+11 更高）→ A 胜（下凹类取放置后柱面最低者）。
    assert dm[10, 5] == 0
    zs = _col_set(out, 10, 5)
    # 选中供体的柱面（g_env+top_dev=15）远低于被替掉的环境高结构（22）
    assert 9 < max(zs) <= 15 and max(zs) < 22
    # (10,20) 三供体都只长高（top_dev=12 > q95≈4）→ 全不合格 → 留空，环境保留
    assert dm[10, 20] == -1
    assert _col_set(out, 10, 20) == set(range(4, 10))


def test_polarity_spike_does_not_flip_recess():
    """单根长高杂柱不得翻转下凹类极性，且杂柱所在柱不选杂柱供体。"""
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _recess_setup(with_spike=True)
    out, dm = compose_geometry_union(
        env, donors, w_env, w_ds,
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="polarity",
    )
    assert dm[10, 7] == 0              # 杂柱供体 C 落选，仍选低水面的 A
    assert max(_col_set(out, 10, 7)) <= 16   # 尖顶未进入复合（柱面≈15）


def test_polarity_recess_via_max_height_shows_ridge():
    """对照：同一 recess 场景用 max_height → 杂柱被选中（复现 v8b 白脊）。"""
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _recess_setup(with_spike=True)
    out, dm = compose_geometry_union(
        env, donors, w_env, w_ds,
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="max_height",
    )
    assert dm[10, 7] == 2  # max_height 选中带杂柱的 donor C
    assert max(_col_set(out, 10, 7)) >= 20  # 尖顶进入复合（白脊）


def test_union_select_rejects_unknown():
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _raised_setup()
    with pytest.raises(ValueError):
        compose_geometry_union(
            env, donors, w_env, w_ds, grid_shape=GRID, select="bogus"
        )


# ── 沿骨架 DP 供体指派与小空洞桥接 ──────────────────────────────────────────


def test_band_paths_line_and_junction():
    from core.topo_compose import band_paths

    band = np.zeros((16, 16), dtype=bool)
    band[5, 2:12] = True  # 一条横带
    paths = band_paths(band)
    cols = set()
    for p in paths:
        cols.update(p)
    # 骨架应覆盖横带中轴
    assert (5, 5) in cols
    assert sum(len(p) for p in paths) >= 8

    band2 = np.zeros((16, 16), dtype=bool)
    band2[5, 2:12] = True
    band2[2:12, 5] = True  # 十字
    paths2 = band_paths(band2)
    assert len(paths2) >= 4  # 十字交叉点拆出 4 臂
    assert any((5, 5) in p for p in paths2)


def test_dp_assign_minimizes_switches():
    from core.topo_compose import dp_donor_assign_path

    path = [(i, 0) for i in range(4)]
    # donor 0: 全可用 top=10；donor 1: 柱 0,1,3 可用 top=11，柱 2 不可用
    top = np.full((2, 8, 8), -np.inf)
    valid = np.zeros((2, 8, 8), dtype=bool)
    for i in range(4):
        top[0, i, 0] = 10.0
        valid[0, i, 0] = True
        if i != 2:
            top[1, i, 0] = 11.0
            valid[1, i, 0] = True
    # 默认惩罚：全程 donor 0（切换 2 次 + 跳变不如稳定的 10）
    a = dp_donor_assign_path(path, top, valid)
    assert a.tolist() == [0, 0, 0, 0]
    # 无切换/跳变惩罚：逐柱取最高（B,B,A,B）
    b = dp_donor_assign_path(path, top, valid, jump_weight=0.0, switch_penalty=0.0)
    assert b.tolist() == [1, 1, 0, 1]


def test_dp_assign_hole_column_stays_empty():
    from core.topo_compose import dp_donor_assign_path

    path = [(i, 0) for i in range(3)]
    top = np.full((1, 8, 8), -np.inf)
    valid = np.zeros((1, 8, 8), dtype=bool)
    valid[0, 0, 0] = True
    valid[0, 2, 0] = True  # 柱 1 无供体
    top[0, 0, 0] = 10.0
    top[0, 2, 0] = 12.0
    a = dp_donor_assign_path(path, top, valid)
    assert a.tolist() == [0, -1, 0]  # 空洞如实保留


def test_bridge_path_gaps_interp_and_span_limit():
    from core.topo_compose import bridge_path_gaps

    path = [(i, 0) for i in range(10)]
    served = np.array([True, False, False, True, True, False, False, False, False, True])
    tops = np.array([10.0, np.nan, np.nan, 14.0, 14.0, np.nan, np.nan, np.nan, np.nan, 20.0])
    b = bridge_path_gaps(path, served, tops, max_span=8)
    # 小段 [1,2]：线性插值 10→14：11.33, 12.67
    assert b[(1, 0)] == pytest.approx(11.333, abs=0.01)
    assert b[(2, 0)] == pytest.approx(12.667, abs=0.01)
    # 大段 [5..8]（4 ≤ 8）也桥：14→20
    assert (5, 0) in b and (8, 0) in b
    b2 = bridge_path_gaps(path, served, tops, max_span=2)
    assert (1, 0) in b2 and (2, 0) in b2      # 短段照桥
    assert (5, 0) not in b2                    # 长段如实留空


def test_bridge_path_gaps_endpoint_onesided():
    from core.topo_compose import bridge_path_gaps

    path = [(i, 0) for i in range(5)]
    served = np.array([False, False, True, True, True])
    tops = np.array([np.nan, np.nan, 9.0, 9.0, 9.0])
    b = bridge_path_gaps(path, served, tops, max_span=4)
    assert b[(0, 0)] == 9.0 and b[(1, 0)] == 9.0  # 端点侧平推


def test_union_dp_matches_percolumn_when_no_penalty():
    """γ=jump=0 时 DP 退化为逐柱 polarity 最优（一致性）。"""
    from core.topo_compose import compose_geometry_union

    env, donors, w_env, w_ds = _raised_setup()
    kw = dict(grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI)
    out_p, dm_p = compose_geometry_union(env, donors, w_env, w_ds, select="polarity", **kw)
    out_d, dm_d = compose_geometry_union(
        env, donors, w_env, w_ds, select="dp",
        switch_penalty=0.0, jump_weight=0.0, **kw,
    )
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(out_d) == key(out_p)
    # 骨架覆盖的带柱上指派一致
    xs = [p for path in [np.argwhere(np.zeros((1,1)))] for p in path]  # placeholder
    assert (dm_d[10, :] == dm_p[10, :]).all()


def test_union_dp_reduces_switches():
    """两供体逐柱交错最优时，DP（默认惩罚）应减少供体切换。"""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    # donor A：偶数 y 柱体高 16、奇数 y 柱体高 12；donor B 反之
    da = [_slab_grid(_all_cols(), z0=4, z1=9)]
    db = [_slab_grid(_all_cols(), z0=4, z1=9)]
    for y in range(32):
        da.append(_column(10, y, range(10, 17 if y % 2 == 0 else 13)))
        db.append(_column(10, y, range(10, 13 if y % 2 == 0 else 17)))
    da, db = np.concatenate(da), np.concatenate(db)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = (da[:, 1] == 10).astype(np.float64)
    wb = (db[:, 1] == 10).astype(np.float64)
    kw = dict(grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI)
    _, dm_pc = compose_geometry_union(env, [da, db], w_env, [wa, wb], select="polarity", **kw)
    _, dm_dp = compose_geometry_union(env, [da, db], w_env, [wa, wb], select="dp", **kw)
    sw = lambda m: int((np.diff(m[10, :]) != 0).sum())
    assert sw(dm_dp) < sw(dm_pc)  # DP 切换更少


def test_union_bridge_fills_pinhole():
    """带内无供体柱被桥接（标 −2），超大空洞如实留空。"""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    # 供体：(10,15) 完全无体素（slab 也挖掉），其余带柱有柱体
    da = [_slab_grid([c for c in _all_cols() if c != (10, 15)], z0=4, z1=9)]
    for y in range(32):
        if y != 15:
            da.append(_column(10, y, range(10, 16)))
    da = np.concatenate(da)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = (da[:, 1] == 10).astype(np.float64)
    out, dm = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="polarity", bridge_max_span=4,
    )
    assert dm[10, 15] == -2  # 桥接标记
    zs = _col_set(out, 10, 15)
    assert max(zs) > 9       # 针孔被填上（柱顶由邻居插值）
    assert zs == set(range(min(zs), max(zs) + 1))


def test_union_bridge_respects_max_span():
    """空洞段 > max_span 的列不桥接。"""
    from core.topo_compose import compose_geometry_union

    env = _slab_grid(_all_cols(), z0=4, z1=9)
    da = [_slab_grid([c for c in _all_cols() if not (c[0] == 10 and 10 <= c[1] <= 25)], z0=4, z1=9)]
    for y in range(32):
        if not (10 <= y <= 25):  # 16 柱长空洞
            da.append(_column(10, y, range(10, 16)))
    da = np.concatenate(da)
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 10] = 1.0
    wa = (da[:, 1] == 10).astype(np.float64)
    out, dm = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=GRID, ground_pct=15.0, smooth_k=1, fill=True, z_hi=Z_HI,
        select="polarity", bridge_max_span=4,
    )
    # 骨架路径上的长空洞留空（donor_map = -1，环境保留平地）
    assert (dm[10, 12:23] == -1).all()


# ── SDEdit 基底（带形薄板 + 半噪声初始点） ───────────────────────────────────


def test_band_slab_occupancy():
    from core.topo_compose import band_slab_occupancy

    w = np.zeros((8, 8))
    w[3, :] = 1.0
    w[5, :] = 0.4
    occ = band_slab_occupancy(w, z_lo=10, z_hi=14, band_thresh=0.5, z_size=32)
    assert occ.shape == (8, 8, 32)
    assert occ[3, 0, 10:14].all() and not occ[3, 0, 9] and not occ[3, 0, 14]
    assert not occ[5, 0].any()   # w<0.5 不占
    assert not occ[0, 0].any()   # w=0 不占
    occ2 = band_slab_occupancy(w, z_lo=30, z_hi=40, z_size=32)
    assert occ2[3, 0, 30:].all()  # z_hi>z_size 时 numpy 截断语义：占满到顶


def test_sdedit_blend_boundaries():
    from core.topo_compose import sdedit_blend

    z_init = np.full((2, 3), 2.0)
    noise = np.full((2, 3), -1.0)
    assert np.allclose(sdedit_blend(z_init, noise, 0.0), z_init)   # t=0 纯基底
    assert np.allclose(sdedit_blend(z_init, noise, 1.0), noise)    # t=1 纯噪声
    assert np.allclose(sdedit_blend(z_init, noise, 0.5), 0.5 * z_init + 0.5 * noise)
    with pytest.raises(ValueError):
        sdedit_blend(z_init, noise, 1.5)
