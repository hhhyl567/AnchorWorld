"""topo 后处理数学组件单测：harmonize 的 Poisson 校正场 + solidify 的覆盖模型。

三个已修 bug 的回归锁：
- harmonize 柱索引轴序转置（对称拓扑下统计隐形）→ 对称性测试；
- solidify footprint 用「两个最大 σ」高估竖直针 → 针/片对比测试；
- 四元数旋转矩阵交叉项符号 → 精确值测试。
"""
from __future__ import annotations

import numpy as np

from scripts.harmonize_band_env import _adapt_factor, _poisson_delta, _seam_contrast
from scripts.solidify_band_surface import coverage_gain, footprint_areas


def _small_band(W=24, H=24, lo=8, hi=16):
    band = np.zeros((W, H), dtype=bool)
    band[lo:hi, lo:hi] = True
    return band


def test_poisson_zero_target_gives_zero_delta():
    band = _small_band()
    t = np.zeros((*band.shape, 3))
    d = _poisson_delta(t, band, lam=4.0, ring_iter=3)
    assert np.abs(d).max() < 1e-9


def test_poisson_dirichlet_boundary_zero():
    band = _small_band()
    t = np.zeros((*band.shape, 3))
    t[..., 0] = 5.0
    d = _poisson_delta(t, band, lam=4.0, ring_iter=3)
    # 求解域外环（region 的最外圈）必须为 0；全域最外圈一定在 region 外或边界上
    assert np.abs(d[0]).max() < 1e-9
    assert np.abs(d[-1]).max() < 1e-9
    assert np.abs(d[:, 0]).max() < 1e-9
    assert np.abs(d[:, -1]).max() < 1e-9


def test_poisson_interior_flat_for_constant_target():
    """常数目标 ⇒ 带芯内部 δ 近似常数（梯度≈0，纹理保留的数学依据）。"""
    band = _small_band()
    t = np.zeros((*band.shape, 3))
    t[..., 1] = 3.0
    d = _poisson_delta(t, band, lam=1.0, ring_iter=3)[..., 1]
    core = d[10:14, 10:14]
    assert np.ptp(core) < 0.05 * abs(core.mean())


def test_poisson_symmetric_band_symmetric_delta():
    """转置对称的带 ⇒ δ 转置对称（轴序错配的回归锁）。"""
    W = H = 24
    band = np.zeros((W, H), dtype=bool)
    i = np.arange(W)
    band[i, i] = True  # 主对角线
    rng = np.random.default_rng(0)
    t1 = rng.normal(size=(W, H)) * band
    t1 = (t1 + t1.T) / 2  # 目标本身转置对称
    t = np.repeat(t1[..., None], 3, axis=2)
    d = _poisson_delta(t, band, lam=2.0, ring_iter=3)[..., 0]
    np.testing.assert_allclose(d, d.T, atol=1e-8)


def test_poisson_strong_anchor_reaches_target():
    band = _small_band()
    t = np.zeros((*band.shape, 3))
    t[..., 0] = 2.0
    d = _poisson_delta(t, band, lam=1.0, ring_iter=3, anchor_w=100.0)[..., 0]
    np.testing.assert_allclose(d[12, 12], 2.0, rtol=0.02)


def test_footprint_identity_quat():
    # identity：Σ=diag(σ²)，水平 xz 块 det = σ0²·σ2²
    q = np.array([[1.0, 0, 0, 0]])
    s = np.log(np.array([[1.0, 2.0, 3.0]]))
    a = footprint_areas(q, s)[0]
    np.testing.assert_allclose(a, np.pi * 1.0 * 3.0, rtol=1e-9)


def test_footprint_unnormalized_quat_same():
    q1 = np.array([[1.0, 0.3, -0.2, 0.5]])
    q2 = q1 * 7.0
    s = np.log(np.array([[0.5, 1.5, 2.0]]))
    np.testing.assert_allclose(footprint_areas(q1, s), footprint_areas(q2, s), rtol=1e-9)


def test_footprint_vertical_needle_is_small():
    """绕 x 轴转 90° 把局部 z 轴（σ=2）转到世界 y（竖直）：水平足迹只剩两个
    小 σ——「两个最大 σ」近似会给 π·√(0.1·2)²，是这里的 20 倍。"""
    q = np.array([[np.cos(np.pi / 4), np.sin(np.pi / 4), 0, 0]])
    s = np.log(np.array([[0.1, 0.1, 2.0]]))
    a = footprint_areas(q, s)[0]
    np.testing.assert_allclose(a, np.pi * 0.1 * 0.1, rtol=1e-6)


def test_footprint_horizontal_pancake_is_large():
    # 局部 z 轴本来就在世界竖直方向（identity）：扁片 σ=(2,2,0.1)
    q = np.array([[1.0, 0, 0, 0]])
    s = np.log(np.array([[2.0, 2.0, 0.1]]))
    a = footprint_areas(q, s)[0]
    np.testing.assert_allclose(a, np.pi * 2.0 * 0.1, rtol=1e-9)  # xz 平面 = σ0·σ2


def test_coverage_gain_closed_form():
    lam, target = 0.3, 0.9
    g = coverage_gain(lam, target, max_gain=10.0)
    assert g > 1.0
    np.testing.assert_allclose(1.0 - np.exp(-g * lam), target, rtol=1e-9)


def test_coverage_gain_caps_at_max_gain():
    g = coverage_gain(1e-6, 0.99, max_gain=3.0)
    assert g == 3.0


def test_coverage_gain_noop_when_already_covered():
    lam = 5.0  # C = 1−exp(−5) ≈ 0.993
    assert coverage_gain(lam, 0.9, max_gain=3.0) == 1.0


def test_seam_contrast_zero_when_fields_match():
    band = _small_band()
    f = np.random.default_rng(0).normal(size=(*band.shape, 3))
    assert _seam_contrast(f, f, band) < 1e-12


def test_seam_contrast_constant_fields():
    """常数场：接缝对比度 = 两常数之差的范数，与带形状无关。"""
    band = _small_band()
    B = np.zeros((*band.shape, 3)); B[..., 0] = 40.0
    E = np.zeros((*band.shape, 3)); E[..., 0] = 10.0
    np.testing.assert_allclose(_seam_contrast(B, E, band), 30.0, rtol=1e-9)


def test_seam_contrast_edge_only():
    """只测带侧边界柱：带芯深处的差异不计入。"""
    band = _small_band()  # 8..15 方块；边界在 lo/hi 圈
    E = np.zeros((*band.shape, 3))
    B = np.zeros((*band.shape, 3))
    B[11, 11, 0] = 100.0  # 带芯深处
    assert _seam_contrast(B, E, band) < 1e-12
    B[8, 8, 1] = 5.0      # 角上边界柱
    assert _seam_contrast(B, E, band) > 0


def test_adapt_factor_scaling_and_clip():
    assert _adapt_factor(12.0, tau=12.0, lo=0.25, hi=2.5) == 1.0
    assert _adapt_factor(0.0, tau=12.0, lo=0.25, hi=2.5) == 0.25
    assert _adapt_factor(120.0, tau=12.0, lo=0.25, hi=2.5) == 2.5
    assert _adapt_factor(6.0, tau=12.0, lo=0.25, hi=2.5) == 0.5
    assert _adapt_factor(5.0, tau=0.0, lo=0.25, hi=2.5) == 1.0  # τ=0 关闭自适应


def test_seam_contrast_chroma_weight():
    """色度折扣：chroma_w 只折 a*b* 分量，L 不变；w=0 时纯 L 距离。"""
    import numpy as np

    band = np.zeros((8, 8), dtype=bool)
    band[2:6, 2:6] = True
    B = np.full((8, 8, 3), [50.0, 0.0, 0.0])
    E = np.full((8, 8, 3), [40.0, 10.0, -20.0])  # ΔL=10, Δa=−10, Δb=+20
    from scripts.harmonize_band_env import _seam_contrast

    full = _seam_contrast(B, E, band, chroma_w=1.0)
    lum_only = _seam_contrast(B, E, band, chroma_w=0.0)
    assert abs(lum_only - 10.0) < 1e-9
    assert abs(full - (100 + 100 + 400) ** 0.5) < 1e-9
    half = _seam_contrast(B, E, band, chroma_w=0.5)
    assert abs(half - (100 + 25 + 100) ** 0.5) < 1e-9
