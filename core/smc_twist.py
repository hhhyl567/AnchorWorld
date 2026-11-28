"""Twisted SMC（Feynman–Kac 序贯蒙特卡洛）用于概念 SS 采样（training-free）。

替代 concept_screen 的盲拒绝采样：K 个粒子在 batch 维并行跑 rectified-flow
Euler，中间时刻由流状态取预测 x̂0 = x_t − t·v̂，稠密化解码成占据后用
**软带内生长覆盖得分** s∈[0,1] 扭转（twist）粒子权重
``w_i ∝ exp(β·(s_i − max s))``，有效样本量不足时系统重采样复制高分粒子。
数学上收敛到 tilted 分布 ``p(x)·exp(β·s(x))``。

通用性硬约束：得分只依赖地图带场（与 ``core.topo_compose.band_growth_coverage``
同一判据、同一参数），无任何按概念类的特例分支；全程无梯度。

本模块为纯函数集合，便于单测；采样循环钩子在
``core/anchorworld/world_multidiffusion.sample_ss_world_multidiffusion`` 的
``smc`` 参数里。
"""

from __future__ import annotations

import numpy as np


def smc_weights(scores, beta: float) -> np.ndarray:
    """``w_i ∝ exp(β·(s_i − max s))``，归一化。``beta=0`` 退化为均匀。"""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if s.size == 0:
        raise ValueError("scores must be non-empty")
    beta = float(beta)
    if beta < 0:
        raise ValueError("beta must be >= 0")
    s = np.where(np.isfinite(s), s, -np.inf)
    m = s.max()
    if not np.isfinite(m):  # 全部 -inf（空占据）→ 均匀
        return np.full(s.size, 1.0 / s.size)
    w = np.exp(beta * (s - m))
    w = np.where(np.isfinite(w), w, 0.0)
    tot = w.sum()
    if tot <= 0:
        return np.full(s.size, 1.0 / s.size)
    return w / tot


def effective_sample_size(weights) -> float:
    """ESS = 1 / Σ w_i²。均匀时 = N，单点退化时 = 1。"""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    tot = w.sum()
    if tot <= 0:
        raise ValueError("weights must have positive sum")
    w = w / tot
    return float(1.0 / np.square(w).sum())


def systematic_resample(weights, *, rng: np.random.Generator | None = None, n: int | None = None) -> np.ndarray:
    """系统重采样（systematic resampling，低方差）。

    返回长度为 ``n``（默认 = 粒子数）的下标数组；每个权重 ≥ 1/N 的粒子
    至少被复制一次，权重为 0 的粒子必被淘汰。
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    tot = w.sum()
    if tot <= 0:
        raise ValueError("weights must have positive sum")
    w = w / tot
    N = w.size
    if n is None:
        n = N
    if rng is None:
        rng = np.random.default_rng()
    u0 = rng.uniform(0.0, 1.0 / n)
    points = u0 + np.arange(n) / n
    cum = np.cumsum(w)
    idx = np.searchsorted(cum, points, side="right")
    return np.clip(idx, 0, N - 1).astype(np.int64)


def dense_band_scores(
    occ,
    planar_w,
    *,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    band_thresh: float = 0.5,
    min_growth: float = 4.0,
    cont_weight: float = 0.0,
) -> np.ndarray:
    """每个粒子的带内复合得分，``[K]`` ∈ [0,1]。

    ``s = (1−λ)·s_growth + λ·s_cont``，``λ = cont_weight``：
    - ``s_growth`` = ``core.topo_compose.band_growth_coverage``（带内柱有概念
      生长的比例，与最终复合所用指标逐值一致）；
    - ``s_cont`` = ``core.topo_compose.band_continuity_ratio`` 的
      ``cont_ratio``（带内占据柱最大 8-连通分量 / 带柱总数）——20 根孤立柱
      与一段 20 连柱在生长项下同分，连续性项把它们区分开，给模型"连续"
      的倾斜压力。``λ=0`` 退化为纯生长得分（现状）。

    lookahead rollout、resample 权重、最终 argmax 选粒必须共用本函数
    （同一参数），保证打分口径唯一。只依赖地图带场与占据，无类特例、无梯度。

    Args:
        occ: ``[K, X, Y, Z]`` bool（或可取 bool 的）稠密占据。
        planar_w: ``[X, Y]`` float ∈ [0,1] 地图带软权重（与复合阶段同一骨架
            距离场，逐柱常量）。
    """
    from core.topo_compose import band_continuity_ratio, band_growth_coverage

    occ = np.asarray(occ)
    if occ.ndim != 4:
        raise ValueError(f"occ shape {occ.shape} expected [K,X,Y,Z]")
    pw = np.asarray(planar_w, dtype=np.float64)
    X, Y = pw.shape
    if occ.shape[1:3] != (X, Y):
        raise ValueError(f"occ planar {occ.shape[1:3]} != planar_w {(X, Y)}")
    lam = float(cont_weight)
    if not (0.0 <= lam <= 1.0):
        raise ValueError("cont_weight must be in [0, 1]")
    out = np.zeros(occ.shape[0], dtype=np.float64)
    for k in range(occ.shape[0]):
        xyz = np.argwhere(occ[k])
        if xyz.shape[0] == 0:
            continue
        coords = np.concatenate(
            [np.zeros((xyz.shape[0], 1), dtype=np.int64), xyz.astype(np.int64)],
            axis=1,
        )
        m = band_growth_coverage(
            coords,
            pw[xyz[:, 0], xyz[:, 1]],
            grid_shape=(X, Y),
            ground_pct=ground_pct,
            smooth_k=smooth_k,
            band_thresh=band_thresh,
            min_growth=min_growth,
        )
        s = m["coverage"]
        if lam > 0.0:
            from core.topo_compose import grown_column_grid

            # 连续性作用于"生长柱"（h_max ≥ min_growth）：全占据口径下概念
            # 世界的地面板几乎铺满带内柱，无判别力；断续的视觉对象 = 生长结构。
            grown = grown_column_grid(
                coords, (X, Y),
                ground_pct=ground_pct, smooth_k=smooth_k, min_growth=min_growth,
            )
            c = band_continuity_ratio(grown, pw, band_thresh=band_thresh)
            s = (1.0 - lam) * s + lam * c["cont_ratio"]
        out[k] = s
    return out


def coarse_schedule(t_pairs, start_idx: int, divisor: int) -> list[tuple[float, float]]:
    """把 ``t_pairs[start_idx:]`` 按 ``divisor`` 合并成粗化 Euler 调度。

    每段合并 ``divisor`` 个原始步：``(pairs[i][0], pairs[j-1][1])``；最后一段
    不足 ``divisor`` 步时照常收尾（终点恒为 0）。``divisor=1`` 为恒等。
    """
    rem = list(t_pairs[int(start_idx):])
    divisor = max(1, int(divisor))
    coarse: list[tuple[float, float]] = []
    i = 0
    while i < len(rem):
        j = min(i + divisor, len(rem))
        coarse.append((rem[i][0], rem[j - 1][1]))
        i = j
    return coarse


def lookahead_scores(
    z,
    coarse,
    *,
    roll_step,
    score_fn,
    samples: int = 1,
    jitter: float = 0.1,
    seed: int = 0,
) -> np.ndarray:
    """值函数估计 V(x_t) ≈ E[s(终局) | x_t]：cheap rollout 的平均终局得分。

    Args:
        z: 当前粒子状态 ``[K, ...]``（torch.Tensor）。
        coarse: :func:`coarse_schedule` 的粗化调度；空列表表示已在终局，
            直接对 ``z`` 打分。
        roll_step: ``(zr, t, t_prev) -> zr'`` 单步粗化 Euler（无重采样）。
        score_fn: ``zr -> [K]`` 终局占据得分（ dense_band_scores 语义）。
        samples: 独立 rollout 数 M。M=1 为纯轨迹延续（无扰动）；
            M>1 时每次 rollout 起点加 ``jitter · t · ε`` 新鲜噪声
            （rollout 噪声与主轨迹独立抽取，做方差缩减）。
        jitter: M>1 时起点扰动相对 t 的强度。
        seed: rollout 噪声种子基。

    Returns:
        ``[K]`` float64，M 次 rollout 终局得分的均值。
    """
    import torch as _torch

    z0 = z
    K = int(z0.shape[0])
    coarse = list(coarse)
    if not coarse:
        return np.asarray(score_fn(z0), dtype=np.float64).reshape(-1)
    samples = max(1, int(samples))
    acc = np.zeros(K, dtype=np.float64)
    for m in range(samples):
        if samples > 1 and float(jitter) > 0.0:
            g = _torch.Generator(device="cpu")
            g.manual_seed(int(seed) * 1009 + m)
            eps = _torch.randn(tuple(z0.shape), generator=g).to(
                device=z0.device, dtype=z0.dtype
            )
            zr = z0 + float(jitter) * float(coarse[0][0]) * eps
        else:
            zr = z0.clone()
        for t, t_prev in coarse:
            zr = roll_step(zr, t, t_prev)
        acc += np.asarray(score_fn(zr), dtype=np.float64).reshape(-1)
    return acc / float(samples)
