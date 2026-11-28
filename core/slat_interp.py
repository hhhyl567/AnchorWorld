"""
SLAT Interp —— MorphAny3D SLAT-空间线性 / slerp 插值的复用层 (Build28)。

MorphAny3D 原始实现在 `Base_code/MorphAny3D/trellis/utils/morphing_utils.py`,
逻辑正确但硬依赖 `trellis.modules.sparse.basic.SparseTensor`。这个 wrapper 做:

1. 把 `SparseTensor` 抽象成 duck-type `{coords: Tensor, feats: Tensor}` —— 单测
   可以用普通 dict 或 dataclass 顶上，不必带 trellis 全栈。
2. 只暴露 **K=2 pairwise fallback** 场景(anchor A 与 anchor B 在 alpha ∈ [0,1]
   位置的插值),对应我们的 barycentric weight 在网格 edge 上退化到二插的情况。
3. 明确 mapping_mode 语义:
   - ``order`` — 简单 index 对齐,要求两 slat feats 长度接近(短的补齐)
   - ``cossim`` — 按 cos-sim argmax 建对,风格差异大时用
   - ``eucdist`` — 按 coord 空间 argmin,几何对齐更好

**为什么不直接调 MorphAny3D 的**:
- 我们的采样路径已经用 pred-level K-cond blending 走通 K≥2(k_cond_sampler.py),
  slat_interp 只作为**离线** SLAT tensor 融合 fallback,例如:
   * anchor cache 里已有的 slat_init 拼一个"半 A 半 B"的初始噪声
   * K=2 baseline 复现 MorphAny3D dual-target 数值对拍
   * 在 pred-level blend 失败时(极端稀疏 coords 不一致)兜底

参考
----
- MorphAny3D `trellis/utils/morphing_utils.py::slat_interp` (线性/slerp)
- 我们的 `core/k_cond_sampler.py` (pred-level,主路径)
- `docs/morphany3d_integration.md`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class SparseLike(Protocol):
    """Duck-type of ``trellis.modules.sparse.basic.SparseTensor``。

    真实 SparseTensor 除了 ``feats/coords`` 还有 `spatial_shape` / `batch_size`
    等字段,但对**离线插值**来说只用 feats/coords 就够。
    """

    feats: Any
    coords: Any


@dataclass
class SparseView:
    """轻量 numpy / torch 兼容的 SparseTensor 视图,方便单测。"""

    feats: Any
    coords: Any


def _to_module(x):
    """dispatch numpy vs torch,让接口对两种后端都能工作。"""
    try:
        import torch

        if isinstance(x, torch.Tensor):
            return torch, x
    except ImportError:
        pass
    import numpy as np

    return np, x


def _align_indices(slat1: SparseLike, slat2: SparseLike, mode: str):
    """返回 ``indices`` 让 ``slat2[indices]`` 与 ``slat1`` 一一对应。

    ``mode`` 语义与 MorphAny3D 一致,见模块头。
    """
    if mode == "order":
        mod, _ = _to_module(slat1.feats)
        n1 = slat1.feats.shape[0]
        n2 = slat2.feats.shape[0]
        if n1 <= n2:
            return mod.arange(n1)
        # 长的循环填短的
        reps = n1 // n2
        tail = n1 % n2
        chunks = [mod.arange(n2)] * reps + [mod.arange(tail)]
        return mod.concatenate(chunks) if mod.__name__ == "numpy" else __import__("torch").cat(chunks)

    if mode == "cossim":
        import torch
        import torch.nn.functional as F

        a = slat1.feats.reshape(slat1.feats.shape[0], -1)
        b = slat2.feats.reshape(slat2.feats.shape[0], -1)
        a = F.normalize(a, dim=-1)
        b = F.normalize(b, dim=-1)
        cs = torch.matmul(a, b.T)
        return torch.argmax(cs, dim=1)

    if mode == "eucdist":
        import torch

        c1 = slat1.coords[:, 1:].float() / slat1.coords.max().float()
        c2 = slat2.coords[:, 1:].float() / slat2.coords.max().float()
        XX = (c1 * c1).sum(dim=1, keepdim=True)
        YY = (c2 * c2).sum(dim=1, keepdim=True).T
        D2 = XX + YY - 2.0 * (c1 @ c2.T)
        D2.clamp_(min=0)
        return torch.argmin(D2, dim=1)

    raise ValueError(f"unknown mapping_mode: {mode}")


def _unique_rows_mask(coords):
    """按行去重的 mask —— 与 MorphAny3D `unique_rows_with_mask` 语义一致。"""
    mod, _ = _to_module(coords)
    if mod.__name__ == "numpy":
        _, idx = mod.unique(coords, axis=0, return_index=True)
        mask = mod.zeros(coords.shape[0], dtype=bool)
        mask[idx] = True
        return mask
    # torch: 回退 python set (与 MorphAny3D 一致)
    seen = set()
    mask = []
    for row in coords.tolist():
        t = tuple(row)
        if t not in seen:
            seen.add(t)
            mask.append(True)
        else:
            mask.append(False)
    import torch

    return torch.tensor(mask, dtype=torch.bool, device=coords.device)


def slat_interp(
    slat1: SparseLike,
    slat2: SparseLike,
    alpha: float,
    mapping_mode: str = "order",
    interp_mode: str = "linear",
    unique: bool = True,
):
    """K=2 pairwise SLAT 线性插值。

    ``result = alpha * slat1 + (1 - alpha) * slat2[indices]``

    coords 走**四舍五入到 int**(与 MorphAny3D 保持一致),避免 sparse conv
    lookup 拿到浮点索引。若 ``unique=True``,合并后重叠 coord 只保留第一次
    出现的行。

    Returns
    -------
    ``SparseView`` (轻量 duck-type)。调用方若要喂给 trellis pipeline,
    需自己包一层 ``SparseTensor(feats=..., coords=...)``。
    """
    indices = _align_indices(slat1, slat2, mapping_mode)

    if interp_mode == "linear":
        f2 = slat2.feats[indices]
        c2 = slat2.coords[indices]
        feats = alpha * slat1.feats + (1 - alpha) * f2
        # int 四舍五入 —— sparse conv 需要整数 coords
        mod, _ = _to_module(slat1.coords)
        raw = alpha * slat1.coords + (1 - alpha) * c2
        if mod.__name__ == "numpy":
            coords = mod.round(raw).astype("int32")
        else:
            coords = raw.round().int()
    elif interp_mode == "slerp":
        feats = feature_interp(slat1.feats, slat2.feats[indices], alpha, mapping_mode="order", interp_mode="slerp")
        mod, _ = _to_module(slat1.coords)
        raw = alpha * slat1.coords + (1 - alpha) * slat2.coords[indices]
        coords = (mod.round(raw).astype("int32") if mod.__name__ == "numpy" else raw.round().int())
    else:
        raise ValueError(f"interp_mode must be 'linear' or 'slerp', got {interp_mode!r}")

    if unique:
        mask = _unique_rows_mask(coords)
        feats = feats[mask]
        coords = coords[mask]

    return SparseView(feats=feats, coords=coords)


def slat_conc(slat1: SparseLike, slat2: SparseLike, dim: int = 0, unique: bool = False) -> SparseView:
    """把 slat1、slat2 沿 ``dim`` 拼接。语义与 MorphAny3D 的 ``slat_conc`` 一致。"""
    mod, _ = _to_module(slat1.feats)
    if mod.__name__ == "numpy":
        feats = mod.concatenate([slat1.feats, slat2.feats], axis=dim)
        coords = mod.concatenate([slat1.coords, slat2.coords], axis=dim)
    else:
        import torch

        feats = torch.cat([slat1.feats, slat2.feats], dim=dim)
        coords = torch.cat([slat1.coords, slat2.coords], dim=dim)

    if unique:
        mask = _unique_rows_mask(coords)
        feats = feats[mask]
        coords = coords[mask]
    return SparseView(feats=feats, coords=coords)


def feature_interp(
    tensor1,
    tensor2,
    alpha: float,
    mapping_mode: str = "order",
    interp_mode: str = "linear",
    indices=None,
):
    """MorphAny3D `feature_interp` 的移植。支持 linear 与 slerp。

    ``mapping_mode='cossim'`` / ``'hungarian'`` 需要外部给 ``indices``,由
    调用方从 `_align_indices` 拿 (这里保持薄接口,和上游一致)。
    """
    if mapping_mode in ("cossim", "hungarian") and indices is not None:
        tensor2 = tensor2[indices]

    if interp_mode == "linear":
        return alpha * tensor1 + (1 - alpha) * tensor2

    if interp_mode == "slerp":
        # 数值稳健的球面线性插值 —— 见 MorphAny3D 原版
        import torch

        a = tensor1
        b = tensor2
        an = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        bn = b / b.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        dot = (an * bn).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        close = (dot.abs() > 0.9999).squeeze(-1)
        theta = torch.acos(dot) * (1 - alpha)
        rel = bn - dot * an
        rel = rel / rel.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        slerp_dir = an * torch.cos(theta) + rel * torch.sin(theta)
        lin = alpha * an + (1 - alpha) * bn
        lin = lin / lin.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        slerp_dir = torch.where(close.unsqueeze(-1), lin, slerp_dir)
        ra = a.norm(dim=-1, keepdim=True)
        rb = b.norm(dim=-1, keepdim=True)
        r = alpha * ra + (1 - alpha) * rb
        return slerp_dir * r

    raise ValueError(f"interp_mode must be 'linear' or 'slerp', got {interp_mode!r}")


def k_weighted_features(
    feats_list: list,
    weights: list[float],
    interp_mode: str = "linear",
) -> Any:
    """K-target 加权平均的通用工具。

    ``linear``: ``sum(w_i * feats_i)``,当权重和为 1 是普通凸组合。
    ``slerp``: 依 log-map / exp-map 在球面上做 Fréchet 均值(近似,只走一步)。

    这个函数是**离线**用的 fallback —— 主路径 K-blending 走
    ``k_cond_sampler.inject_sampler_k_target`` (pred-level),这里更多是给
    dry-run / 单测 / 数值对拍用。

    Precond: ``len(feats_list) == len(weights) > 0``,权重非负,sum ≈ 1
    (不强制,内部会 normalize)。
    """
    assert len(feats_list) == len(weights) > 0
    mod, _ = _to_module(feats_list[0])
    ws = list(weights)
    s = float(sum(ws))
    ws = [w / s for w in ws] if s > 0 else [1.0 / len(ws)] * len(ws)

    if interp_mode == "linear":
        out = ws[0] * feats_list[0]
        for w, f in zip(ws[1:], feats_list[1:]):
            out = out + w * f
        return out

    if interp_mode == "slerp":
        # K-way slerp 近似:两两 slerp 折叠(顺序有影响,但对我们的 4-anchor
        # small K 而言够用;严格 Fréchet 均值超出 fallback 范畴)。
        import torch

        assert isinstance(feats_list[0], torch.Tensor), "slerp 只支持 torch tensor"
        acc = feats_list[0]
        wsum = ws[0]
        for w, f in zip(ws[1:], feats_list[1:]):
            new_wsum = wsum + w
            if new_wsum <= 0:
                continue
            alpha = wsum / new_wsum  # 当前 acc 的相对权重
            acc = feature_interp(acc, f, alpha=alpha, interp_mode="slerp")
            wsum = new_wsum
        return acc

    raise ValueError(f"interp_mode must be 'linear' or 'slerp', got {interp_mode!r}")
