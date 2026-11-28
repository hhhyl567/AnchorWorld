"""构造连续曲面通道（compose_surface_channel）单测。"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import compose_surface_channel, estimate_ground_map

GRID = (32, 32)


def _col(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


def _setup(band_x=16, env_lo=4, env_hi=9, bump_y=None):
    """环境：平地 slab；可选带内一处地形跳变。"""
    parts = [_col(x, y, range(env_lo, env_hi + 1)) for x in range(32) for y in range(32)]
    if bump_y is not None:
        for y in bump_y:
            parts.append(_col(band_x, y, range(10, 18)))  # 带内高地形
    env = np.concatenate(parts, axis=0)
    w = np.zeros(GRID, dtype=np.float64)
    w[band_x, :] = 1.0
    w[band_x - 1, :] = 0.5
    w[band_x + 1, :] = 0.5
    return env, w


def test_surface_flat_full_coverage_and_offband_intact():
    """贴地型：带内柱柱有概念板（构造保证覆盖=1）、带外逐位不变。"""
    env, w = _setup()
    out, prov, st = compose_surface_channel(
        env, w, polarity=+1, depth_stats=None,
        ground_pct=15.0, smooth_k=1, plate_h=2, z_hi=31,
    )
    band_cols = [(16, y) for y in range(32)]
    for x, y in band_cols:
        assert prov[x, y].sum() >= 2  # 薄板 plate_h=2
    # 带外（w=0）逐位不变
    off = out[(out[:, 1] != 16) & (out[:, 1] != 15) & (out[:, 1] != 17)]
    env_off = env[(env[:, 1] != 16) & (env[:, 1] != 15) & (env[:, 1] != 17)]
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(off) == key(env_off)


def test_surface_recess_below_base():
    """下凹型：槽面 < 基准曲面，实心填充柱，prov=概念。"""
    env, w = _setup()
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
    )
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    # 带芯柱：槽面 = g − δ(=2)，填充柱 [g−4, g−2] 实心
    zs = set(out[(out[:, 1] == 16) & (out[:, 2] == 5)][:, 3].tolist())
    gcol = int(np.floor(g[16, 5]))
    assert max(zs) == gcol - 2  # 槽面低于地面 δ=2
    assert min(zs) == gcol - 4  # 槽底
    assert zs == set(range(min(zs), max(zs) + 1))  # 实心
    assert prov[16, 5].sum() == 3  # 填充柱 3 层标概念


def test_surface_base_smooths_terrain_jump():
    """带内地形突跳（slab→高台）被沿骨架平滑：相邻柱 |ΔS| 有上界。"""
    env, w = _setup(bump_y=range(14, 19))
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    # 带内柱 g 突跳：y<14 g=4，y∈[14,19) 高台 g=8（p15 高柱 → g 上移）
    from core.topo_compose import band_paths

    band = w > 0.5
    paths = band_paths(band)
    from core.topo_compose import _smooth_base_surface

    B = _smooth_base_surface(g, paths, band, smooth_win=9)
    d = np.abs(np.diff(B[16, :]))
    assert d.max() < 3.0  # 平滑后相邻柱跳变有界（原始突跳 ~4）


def test_surface_shoulder_feather_monotone():
    """带芯内 w 渐变：板厚恒 = plate_h；w ≥ clear_thresh 处放置、以下不放置。"""
    env, w = _setup()
    w[16, :] = 1.0
    w[15, :] = 0.75
    w[17, :] = 0.25
    out, prov, st = compose_surface_channel(
        env, w, polarity=+1, ground_pct=15.0, smooth_k=1, plate_h=2, z_hi=31,
    )
    # 带芯（w ≥ 0.5）：板厚 = plate_h；肩带（w < 0.5）：无板
    assert prov[16, 5].sum() == 2
    assert prov[15, 5].sum() == 2
    assert prov[17, 5].sum() == 0


def test_surface_flat_shoulder_below_clear_thresh_intact():
    """贴地型：w < clear_thresh 的肩带环境逐位不变（切割与放置同阈值）。"""
    env, w = _setup()  # 肩带 x=15/17 恰在 w=0.5（含）；把 x=17 压到 0.4
    w[17, :] = 0.4
    out, prov, st = compose_surface_channel(
        env, w, polarity=+1, ground_pct=15.0, smooth_k=1, plate_h=2, z_hi=31,
    )
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    # x=17 肩带：无概念体素、环境逐位一致
    assert prov[17].sum() == 0
    assert key(out[out[:, 1] == 17]) == key(env[env[:, 1] == 17])
    # 带芯 x=16 仍有板
    assert prov[16].sum() >= 2 * 32
    # 切割网格口径：肩带 cut = 柱顶（未切）
    assert np.all(st["cut_grid"][17, :] >= 9.0 - 1e-9)


def test_surface_empty_env_still_places():
    env, w = _setup()
    out, prov, st = compose_surface_channel(
        np.zeros((0, 4), dtype=np.int64), w, polarity=+1, ground_pct=15.0,
        smooth_k=1, z_hi=31,
    )
    assert prov.sum() > 0  # 空环境也能放概念板


# ── 岸沿齐平（bank_trim/bank_h，仅 polarity<0）─────────────────────────────


def _setup_bank_tree():
    """平地 env + 带芯 x=16（w=1）+ 肩 x=15/17（w=0.5）；**肩带**高树柱 x=17,y=5。

    暴露面 face=(1−w)(top−g) 只出现在 w<1 的肩带柱（w=1 带芯 face=0），
    故树必须种在肩带列才考验 bank_trim。
    """
    env, w = _setup()
    env = np.concatenate([env, _col(17, 5, range(10, 30))], axis=0)  # 高柱顶 29
    return env, w


def test_bank_trim_caps_face_and_wedge_filled():
    """bank_h：高柱切割面压到 surf+bank_h，水柱实心填到该线（楔形体素=概念）。"""
    env, w = _setup_bank_tree()
    kw = dict(polarity=-1, depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
              ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31)
    out1, prov1, st1 = compose_surface_channel(env, w, **kw)
    out2, prov2, st2 = compose_surface_channel(env, w, bank_h=3.0, **kw)
    # 肩带树柱 (17,5) w=0.5：无 bank_h 时 env 保留到 cut=0.5(B−2)+0.5·29（≈16），
    # 水柱顶 = surf≈3.5 → 暴露面 ~12；bank_h=3 时 env 截到 surf+3、水填到 surf+3。
    zs1 = set(out1[(out1[:, 1] == 17) & (out1[:, 2] == 5)][:, 3].tolist())
    zs2 = set(out2[(out2[:, 1] == 17) & (out2[:, 2] == 5)][:, 3].tolist())
    assert max(zs1) >= 12           # 原本树截断处很高（暴露大切面）
    assert max(zs2) <= 9            # bank_trim 后柱顶 ≈ surf+3（取整余量 ≤1）
    assert max(zs2) > max(zs1) - 12 + 3  # 水面确实抬升贴合
    # 楔形体素（原水面以上、新水面以下）标概念
    assert prov2[17, 5, max(zs2) - 1] == 1
    assert prov2[17, 5, max(zs2)] == 1
    # 平地列（face=0）逐位一致
    flat1 = out1[(out1[:, 1] == 16) & (out1[:, 2] == 20)][:, 3]
    flat2 = out2[(out2[:, 1] == 16) & (out2[:, 2] == 20)][:, 3]
    assert set(flat1.tolist()) == set(flat2.tolist())


def test_bank_trim_offband_intact():
    """bank_h 不动带外（w=0 列逐位一致），且 bank_h=0 默认行为不变。"""
    env, w = _setup_bank_tree()
    kw = dict(polarity=-1, depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
              ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31)
    out0, prov0, _ = compose_surface_channel(env, w, **kw)
    out2, prov2, _ = compose_surface_channel(env, w, bank_h=3.0, **kw)
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    # 带外（x∉{15,16,17}）逐位一致
    off0 = key(out0[(out0[:, 1] != 16) & (out0[:, 1] != 15) & (out0[:, 1] != 17)])
    off2 = key(out2[(out2[:, 1] != 16) & (out2[:, 1] != 15) & (out2[:, 1] != 17)])
    assert off0 == off2
    # bank_h=0 与默认（不传）逐位一致
    outD, provD, _ = compose_surface_channel(env, w, bank_h=0.0, **kw)
    assert np.array_equal(out0, outD) and np.array_equal(prov0, provD)


# ── Lipschitz 坡度受限切割（slope_cut，仅 polarity<0）───────────────────────


def _setup_slope():
    """平地 env（z 4..9，g≈4.x，top=9），带芯 x=16（w=1）+ 肩 x=15/17（w=0.5）。"""
    return _setup()


def test_slope_cut_slope_bound():
    """cut ≤ 包络恒成立；包络活动区（cut==envelope<top）4 邻域 |Δcut| ≤ λ。"""
    from core.topo_compose import cone_envelope

    env, w = _setup_slope()
    lam = 1.0
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        slope_cut=True, slope_lambda=lam,
    )
    cut = st["cut_grid"]
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    band = w > 0.5
    seed = np.full(GRID, np.inf)
    seed[band] = (g - 2.0)[band]
    envl = cone_envelope(seed, lam)
    assert np.all(cut <= envl + 1e-9)          # min(top) 只会更低
    active = cut < 9.0 - 1e-9                   # 包络活动区（未被封顶）
    assert np.allclose(cut[active], np.minimum(envl, np.where(band, g - w * 2.0, np.inf))[active])
    for ax in (0, 1):
        d = np.abs(np.diff(cut, axis=ax))
        both = np.take(active, range(active.shape[ax] - 1), axis=ax) & np.take(
            active, range(1, active.shape[ax]), axis=ax)
        assert float(d[both].max(initial=0.0)) <= lam + 1e-9


def test_slope_cut_offband_intact():
    """带外严格不变：cut ≥ 柱顶的 w=0 柱与输入逐位一致。"""
    env, w = _setup_slope()
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        slope_cut=True, slope_lambda=1.0,
    )
    cut = st["cut_grid"]
    yy, xx = np.mgrid[0:32, 0:32]
    intact = (w[xx, yy] == 0) & (cut >= 9.0 - 1e-9)  # 柱顶 9 处不切
    assert intact.any()
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    sel_out = intact[out[:, 1], out[:, 2]]
    sel_env = intact[env[:, 1], env[:, 2]]
    assert key(out[sel_out]) == key(env[sel_env])


def test_slope_cut_core_exact_and_slope_shape():
    """带芯仍精确切到概念面；切口离带芯每柱抬升 = λ（斜坡而非悬崖）。"""
    env, w = _setup_slope()
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        slope_cut=True, slope_lambda=1.0,
    )
    cut = st["cut_grid"]
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    assert np.allclose(cut[16, :], g[16, :] - 2.0)   # 带芯 = 概念面 S−δ
    assert np.allclose(cut[15, :], g[15, :] - 1.0)   # 肩 w=0.5 = S−w·δ
    assert np.allclose(cut[17, :], g[17, :] - 1.0)
    assert np.allclose(cut[14, :], g[14, :])         # 区外第一柱 = 肩+λ = g
    assert np.allclose(cut[13, :], g[13, :] + 1.0)   # 再外一柱 = g+λ
    # 带芯 env 体素 z ≤ 概念面保留、水柱放置（与旧路径口径一致）
    zs = set(out[(out[:, 1] == 16) & (out[:, 2] == 5)][:, 3].tolist())
    gcol = int(np.floor(g[16, 5]))
    assert max(zs) == gcol - 2 and min(zs) == gcol - 4
    assert prov[16, 5].sum() == 3


def test_slope_cut_positive_polarity_untouched():
    """贴地型（+1）不受 slope_cut 影响（与默认路径逐位一致）。"""
    env, w = _setup()
    kw = dict(polarity=+1, depth_stats=None, ground_pct=15.0, smooth_k=1,
              plate_h=2, z_hi=31)
    out0, prov0, _ = compose_surface_channel(env, w, **kw)
    out1, prov1, _ = compose_surface_channel(env, w, slope_cut=True, **kw)
    assert np.array_equal(out0, out1) and np.array_equal(prov0, prov1)


def test_cone_envelope_exact_and_lipschitz():
    """cone_envelope：单点种子 = seed+λ·d4；任意 4 邻域 |Δ| ≤ λ。"""
    from core.topo_compose import cone_envelope

    seed = np.full((9, 9), np.inf)
    seed[4, 4] = 10.0
    S = cone_envelope(seed, 1.0)
    yy, xx = np.mgrid[0:9, 0:9]
    d4 = np.abs(xx - 4) + np.abs(yy - 4)
    assert np.allclose(S, 10.0 + d4)
    assert float(np.diff(S, axis=0).max()) <= 1.0 + 1e-9
    assert float(np.diff(S, axis=1).max()) <= 1.0 + 1e-9


# ── harmonic 基准曲面（方向 B：Dirichlet 能量最小化基面） ────────────────────


def _dirichlet_energy(B, band):
    """带域上的离散 Dirichlet 能量 Σ_{c~c'} (B_c − B_c')²（每条边计一次）。"""
    e = 0.0
    e += float(((B[1:, :] - B[:-1, :]) ** 2)[band[1:, :] | band[:-1, :]].sum())
    e += float(((B[:, 1:] - B[:, :-1]) ** 2)[band[:, 1:] | band[:, :-1]].sum())
    return e


def test_harmonic_constant_ground_identity():
    """常数地面 ⇒ 带内调和解恒等于该常数（常数函数调和）。"""
    from core.topo_compose import _harmonic_base_surface

    g = np.full((24, 24), 7.0)
    band = np.zeros((24, 24), dtype=bool)
    band[10:14, 4:20] = True
    B = _harmonic_base_surface(g, band)
    assert np.allclose(B[band], 7.0)
    assert np.allclose(B[~band], 7.0)


def test_harmonic_linear_ground_exact():
    """线性地面（离散调和）⇒ 带内解精确等于线性延拓，无平滑损耗。"""
    from core.topo_compose import _harmonic_base_surface

    yy, xx = np.mgrid[0:24, 0:24]
    g = 3.0 + 0.5 * xx + 0.25 * yy
    band = np.zeros((24, 24), dtype=bool)
    band[8:16, 8:16] = True
    B = _harmonic_base_surface(g, band)
    assert np.allclose(B[band], g[band], atol=1e-8)


def test_harmonic_maximum_principle():
    """最大值原理：带内解夹在边界（邻接非带柱 g 值）的 min/max 之间——无过冲。"""
    from core.topo_compose import _harmonic_base_surface

    rng = np.random.default_rng(0)
    g = 5.0 + rng.normal(0, 2.0, size=(32, 32))
    band = np.zeros((32, 32), dtype=bool)
    band[12:20, 6:26] = True
    B = _harmonic_base_surface(g, band)
    from scipy.ndimage import binary_dilation

    boundary = binary_dilation(band) & ~band
    lo, hi = g[boundary].min(), g[boundary].max()
    assert B[band].min() >= lo - 1e-8
    assert B[band].max() <= hi + 1e-8


def test_harmonic_energy_leq_smooth():
    """调和解的 Dirichlet 能量 ≤ smooth 档（能量最小化子的定义性质）。"""
    from core.topo_compose import (
        _harmonic_base_surface,
        _smooth_base_surface,
        band_paths,
    )

    env, w = _setup(bump_y=range(14, 19))
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    band = w > 0.5
    B_h = _harmonic_base_surface(g, band)
    B_s = _smooth_base_surface(g, band_paths(band), band, smooth_win=9)
    # 带外两者都等于 g（smooth 档带外回落 g），能量差只来自带内/边界
    assert _dirichlet_energy(B_h, band) <= _dirichlet_energy(B_s, band) + 1e-8


def test_harmonic_nan_ground_filled():
    """g 含 NaN（空柱）⇒ 最近邻填补后求解，输出全场有限。"""
    from core.topo_compose import _harmonic_base_surface

    g = np.full((20, 20), 6.0)
    g[3:6, 3:6] = np.nan
    band = np.zeros((20, 20), dtype=bool)
    band[4, 0:20] = True  # 穿过 NaN 区
    B = _harmonic_base_surface(g, band)
    assert np.isfinite(B).all()
    assert np.allclose(B[band], 6.0)  # 四周皆 6 ⇒ 带内也是 6


def test_harmonic_anchor_pulls_to_ground():
    """anchor>0（screened Poisson）：带内向 g 回拉，介于纯调和与 g 之间。"""
    from core.topo_compose import _harmonic_base_surface

    g = np.full((30, 30), 4.0)
    band = np.zeros((30, 30), dtype=bool)
    band[13:17, 2:28] = True
    g[band] = 10.0  # 带内地面隆起：纯调和忽略它（只看边界），anchor 会向 10 拉
    B0 = _harmonic_base_surface(g, band, anchor=0.0)
    Ba = _harmonic_base_surface(g, band, anchor=1.0)
    assert np.allclose(B0[band], 4.0, atol=1e-6)   # 边界全 4 ⇒ 纯调和全 4
    assert Ba[band].mean() > 4.5                    # anchor 拉向带内 g=10
    assert Ba[band].mean() < 10.0


def test_compose_base_surface_harmonic_runs():
    """compose_surface_channel 接 base_surface='harmonic'：下凹型全流程可跑、
    槽面仍低于基准、带外不变。"""
    env, w = _setup()
    out, prov, st = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -2.0, "fill_thick_median": 2.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
        base_surface="harmonic",
    )
    g = estimate_ground_map(env, GRID, ground_pct=15.0, smooth_k=1)
    zs = set(out[(out[:, 1] == 16) & (out[:, 2] == 5)][:, 3].tolist())
    gcol = int(np.floor(g[16, 5]))
    assert max(zs) == gcol - 2
    assert zs == set(range(min(zs), max(zs) + 1))  # 实心水柱
    # 带外逐位不变
    off = out[(out[:, 1] != 16) & (out[:, 1] != 15) & (out[:, 1] != 17)]
    env_off = env[(env[:, 1] != 16) & (env[:, 1] != 15) & (env[:, 1] != 17)]
    key = lambda a: set((a[:, 1] * 32 + a[:, 2]) * 64 + a[:, 3])
    assert key(off) == key(env_off)


def test_compose_base_surface_invalid_rejected():
    env, w = _setup()
    with pytest.raises(ValueError):
        compose_surface_channel(
            env, w, polarity=+1, ground_pct=15.0, smooth_k=1, z_hi=31,
            base_surface="bogus",
        )


def test_harmonic_map_edge_neumann_no_droop():
    """带触及地图边缘：零通量 Neumann，常数地面不向 0 下垂（回归测试）。"""
    from core.topo_compose import _harmonic_base_surface

    g = np.full((20, 20), 6.0)
    band = np.zeros((20, 20), dtype=bool)
    band[4, :] = True  # 贯通整行，两端触图界
    B = _harmonic_base_surface(g, band)
    assert np.allclose(B[band], 6.0)


def test_harmonic_full_map_band_pinned():
    """带覆盖全图（无 Dirichlet 边界）：奇异性守卫钉首柱，解有限且 = 钉值。"""
    from core.topo_compose import _harmonic_base_surface

    g = np.arange(16, dtype=np.float64).reshape(4, 4)
    band = np.ones((4, 4), dtype=bool)
    B = _harmonic_base_surface(g, band)
    assert np.isfinite(B).all()
    assert np.allclose(B, g[0, 0])  # 单钉 + 全 Neumann ⇒ 常数解 = 钉值


def test_fill_down_bridges_gap_to_environment_top():
    """支撑只补到下方环境顶面并与之 6-邻接，支撑段归环境。"""
    from core.topo_compose import compose_surface_channel

    parts = [_col(x, y, range(0, 41)) for x in range(24) for y in range(24)
             if not (x == 12 and y == 12)]
    parts.append(_col(12, 12, range(0, 21)))
    env = np.concatenate(parts, axis=0)
    w = np.zeros((24, 24))
    w[12, :] = 1.0
    kw = dict(polarity=-1,
              depth_stats={"bot_dev_p10": -1.0, "fill_thick_median": 1.0},
              ground_pct=100.0, smooth_k=1, max_dig=4.0, z_hi=63)
    out, prov, _ = compose_surface_channel(env, w, **kw)
    zs = sorted(out[(out[:, 1] == 12) & (out[:, 2] == 12)][:, 3].tolist())
    assert zs[0] == 0
    assert zs == list(range(zs[-1] + 1))
    con_z = np.where(prov[12, 12, :] > 0)[0]
    assert len(con_z) > 0 and con_z.min() > 21
    assert not bool((prov[12, 12, :21] > 0).any())

    out3, prov3, _ = compose_surface_channel(env, w, fill_down=False, **kw)
    zs3 = sorted(out3[(out3[:, 1] == 12) & (out3[:, 2] == 12)][:, 3].tolist())
    concept_bottom = int(np.where(prov3[12, 12] > 0)[0].min())
    assert concept_bottom > 21
    assert concept_bottom - 1 not in zs3


def test_fill_down_never_uses_world_base_as_support():
    """槽底已低于原壳柱底时不额外加深，更不填到 z_lo。"""
    from core.topo_compose import compose_surface_channel

    parts = [_col(x, y, range(0, 31)) for x in range(24) for y in range(24)
             if not (x == 12 and y == 12)]
    parts.append(_col(12, 12, range(20, 23)))
    env = np.concatenate(parts, axis=0)
    w = np.zeros((24, 24))
    w[12, :] = 1.0
    out, _, _ = compose_surface_channel(
        env, w, polarity=-1,
        depth_stats={"bot_dev_p10": -1.0, "fill_thick_median": 1.0},
        ground_pct=15.0, smooth_k=1, max_dig=4.0, z_hi=31,
    )
    zs = out[(out[:, 1] == 12) & (out[:, 2] == 12)][:, 3]
    assert zs.min() > 0
    assert zs.max() <= 31
