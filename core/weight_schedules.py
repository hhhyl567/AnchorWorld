"""
Weight Schedules —— alpha 时间表、barycentric 核函数、权重预处理工具。

用途：
- tile_grid 里生成不同插值模式的空间权重
- multi_target_morphing 里对时间步的 alpha 做非均匀调度（可选）
"""

from __future__ import annotations

import math
from typing import Sequence


def bilinear_4corners(pos: tuple[float, float], corners: Sequence[tuple[float, float]]) -> list[float]:
    """4-anchor 矩形 bilinear 权重。

    corners 顺序约定：[TL, TR, BL, BR]（top-left, top-right, bottom-left, bottom-right）
    坐标约定：pos = (x, y)，x 增大向右，y 增大向下。
    """
    if len(corners) != 4:
        raise ValueError("bilinear_4corners 需要 4 个 corner")
    (x0, y0), (x1, _), (_, y1), _ = corners
    px, py = pos
    if x1 == x0 or y1 == y0:
        raise ValueError("corners 退化为一条线")
    u = (px - x0) / (x1 - x0)
    v = (py - y0) / (y1 - y0)
    u = min(max(u, 0.0), 1.0)
    v = min(max(v, 0.0), 1.0)
    w_tl = (1 - u) * (1 - v)
    w_tr = u * (1 - v)
    w_bl = (1 - u) * v
    w_br = u * v
    return [w_tl, w_tr, w_bl, w_br]


def softmax_rbf(pos: tuple[float, float], anchors: Sequence[tuple[float, float]], temperature: float = 1.0) -> list[float]:
    """任意锚点数的 exp(-d^2/T) softmax。

    Args:
        pos: (x, y)
        anchors: [(x_i, y_i), ...]
        temperature: RBF 温度。越小越"贴身"，越大越平滑
    """
    if temperature <= 0:
        raise ValueError("temperature 必须 > 0")
    logits = [-((pos[0] - ax) ** 2 + (pos[1] - ay) ** 2) / temperature for ax, ay in anchors]
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def normalize_and_prune(weights: Sequence[float], threshold: float = 1e-3) -> tuple[list[int], list[float]]:
    """丢掉 < threshold 的 anchor，重新归一。返回 (active_indices, active_weights)。

    若所有权重都 < threshold，退化为取 argmax。
    """
    active = [(i, w) for i, w in enumerate(weights) if w >= threshold]
    if not active:
        i_max = max(range(len(weights)), key=lambda i: weights[i])
        return [i_max], [1.0]
    idx = [i for i, _ in active]
    ws = [w for _, w in active]
    s = sum(ws)
    return idx, [w / s for w in ws]
