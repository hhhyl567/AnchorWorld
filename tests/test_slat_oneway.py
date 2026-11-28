"""单向外观融合（oneway SLAT）钉扎语义单测。

验证核心不变量：Pass B 每步把 env 体素钉回 Pass A 干净特征的当前噪声水平
重噪声版，终局（t=0）env 体素与 Pass A **逐位一致**（零污染）；概念体素
自由去噪不受影响。
"""

from __future__ import annotations

import torch

from core.topo_compose import repaint_known


def test_oneway_pin_final_equals_pass_a():
    rng = torch.Generator().manual_seed(0)
    N, C = 12, 8
    ref = torch.randn(N, C)          # Pass A 干净特征（规范化空间）
    eps = torch.randn(N, C)          # Pass B 初始噪声（固定）
    mask = torch.zeros(N, dtype=torch.bool)
    mask[:7] = True                  # 前 7 个 = env（钉扎）
    feats = eps.clone()
    for t_prev in (0.9, 0.7, 0.5, 0.3, 0.1, 0.0):
        feats = feats + torch.randn(N, C, generator=rng) * 0.2  # 自由去噪扰动
        feats = repaint_known(feats, ref, eps, mask, t_prev)
    assert torch.equal(feats[mask], ref[mask])          # env 零污染（逐位）
    assert not torch.allclose(feats[~mask], ref[~mask]) # 概念体素自由演化


def test_oneway_pin_broadcast_and_intermediate():
    """[N] 掩码对 [N,C] 特征广播；中间时刻 = 线性重噪声。"""
    ref = torch.full((5, 3), 2.0)
    eps = torch.full((5, 3), -1.0)
    z = torch.full((5, 3), 99.0)
    mask = torch.tensor([True, False, True, False, True])
    out = repaint_known(z, ref, eps, mask, 0.5)
    assert torch.allclose(out[mask], 0.5 * ref[mask] + 0.5 * eps[mask])
    assert torch.allclose(out[~mask], z[~mask])


def test_slat_renorm_roundtrip():
    """Pass A 输出（反规范化）重归一化的数学：x_norm = (x − mean)/std。"""
    mean = torch.randn(1, 8)
    std = torch.rand(1, 8) + 0.5
    x_norm = torch.randn(20, 8)
    x_denorm = x_norm * std + mean
    back = (x_denorm - mean) / std
    assert torch.allclose(back, x_norm, atol=1e-5)


def test_concept_pin_mask_shell_unpins():
    """pin_thresh 语义：默认 0.5（0/1 权重与旧口径一致）；壳层（dilate 权重 0.5）
    在 thresh=0 时解钉，核心概念体素两种阈值下都解钉。"""
    from core.anchorworld.world_multidiffusion import _concept_pin_mask

    # 行：核心概念(1.0) / 壳层(0.5) / 纯环境(0.0)
    pw = torch.tensor([[1.0], [0.5], [0.0]])
    m05 = _concept_pin_mask(pw, 0.5)
    assert m05.tolist() == [True, False, False]
    m00 = _concept_pin_mask(pw, 0.0)
    assert m00.tolist() == [True, True, False]
    # 0/1 权重下两阈值等价（assemble/dilate=0 行为不变）
    pw01 = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
    assert (_concept_pin_mask(pw01, 0.5) == _concept_pin_mask(pw01, 0.0)).all()
