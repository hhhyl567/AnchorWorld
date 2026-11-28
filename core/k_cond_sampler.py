"""
K-Cond Sampler Injection —— 采样阶段把 K 个 anchor 的 cond 加权融合。

在整个 pipeline 里的位置：
    per_tile_morph → 调本模块的 context manager → 采样器每步 K 次 forward 加权 → SLAT

核心设计：**pred-level weighted blending**
    每个 denoising step 里，对 K 个 cond 各跑一次 model forward，得到 K 个
    noise prediction，然后按 weights 加权求和：
        pred_final = sum(w_i * pred_i)
    CFG 只在最终 pred 上应用一次（省一次 uncond forward）

为什么不做 final-SLAT 加权：
    见 docs/known_pitfalls.md #1 —— 不同 anchor 的 SLAT active voxel 不同，
    直接 blend feats 会破坏后续 sparse conv。pred-level blending 保证所有 K
    次 forward 用同一份 x_t.coords。

复用点：
- Code_base/MorphAny3D/trellis/pipelines/trellis_image_to_3d.py 里的
  `inject_sampler_multi_image` 是我们的模板（multidiffusion 分支做的是
  uniform mean，我们改成 weighted sum）
- FlowEulerSampler._inference_model 是 monkey-patch 目标
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Sequence

import numpy as np

# core._env 必须先注入 sys.path
from . import _env  # noqa: F401


def _normalize_weights(weights: Sequence[float]) -> list[float]:
    """归一到 sum=1；若全 0，退化为 uniform。"""
    w = np.asarray(weights, dtype=np.float64)
    s = w.sum()
    if s <= 1e-8:
        return [1.0 / len(w)] * len(w)
    return (w / s).tolist()


def stack_conds(cond_list: Sequence[dict]) -> dict:
    """把 K 个 pipeline.get_cond 结果沿 dim 0 拼成 K-cond 输入。

    每个 get_cond 返回 {"cond": Tensor[1, T, C], "neg_cond": Tensor[1, T, C]}
    Returns:
        {"cond": Tensor[K, T, C], "neg_cond": Tensor[1, T, C]}  # neg 只留一份
    """
    import torch

    conds = torch.cat([c["cond"] for c in cond_list], dim=0)
    neg = cond_list[0]["neg_cond"][:1]
    return {"cond": conds, "neg_cond": neg}


@contextmanager
def inject_sampler_k_target(
    pipeline,
    sampler_name: str,
    weights: Sequence[float],
    apply_cfg: bool = True,
) -> Iterator[None]:
    """Context manager：在其内部，指定 sampler 的 `_inference_model` 被替换为
    K 个 cond 加权 forward + 单次 uncond CFG。

    调用方需要负责把 K 个 cond 沿 dim 0 拼好（用 :func:`stack_conds`），然后照常
    传入 ``pipeline.sample_sparse_structure`` / ``sample_slat`` 的 cond dict。

    实现细节
    --------
    我们 monkey-patch 的是 ``FlowEulerGuidanceIntervalSampler._inference_model``。
    上层 ``_get_model_prediction`` 会用位置参数调用::

        sampler._inference_model(model, x_t, t, cond, step_idx, **kwargs)

    其中 ``kwargs`` 至少含 ``neg_cond, cfg_strength, cfg_interval``（由
    ``FlowEulerGuidanceIntervalSampler.sample`` 一路 push 下来）。所以我们的
    replacement 必须 **接收 step_idx 作为位置参数**。

    我们直接调用 ``FlowEulerSampler._inference_model``（跳过 CFG mixin）拿到 K
    个 conditional prediction，加权融合后按 guidance-interval 语义手动做一次
    CFG。这样 CFG 只算 **一次 uncond forward**，而不是 K 次。

    Args:
        pipeline: MorphAny3D/TRELLIS pipeline 实例
        sampler_name: "sparse_structure_sampler" | "slat_sampler"
        weights: length K，sum 应 ≈ 1；本函数内部会 renormalize
        apply_cfg: 是否做 CFG（默认走 sampler 传入的 cfg_strength）

    Yields:
        None（enter 时替换 ``_inference_model``；exit 时恢复原方法）

    Example:
        >>> merged = stack_conds([cache_nw["cond_dict"], cache_ne["cond_dict"]])
        >>> with inject_sampler_k_target(pipeline, "slat_sampler", [0.5, 0.5]):
        ...     slat = pipeline.sample_slat(merged, coords, {})
    """
    from trellis.pipelines.samplers import FlowEulerSampler

    sampler = getattr(pipeline, sampler_name)
    weights_norm = _normalize_weights(weights)
    K = len(weights_norm)

    # 备份原方法
    old_infer = sampler._inference_model

    def _new_inference_model(
        self,
        model,
        x_t,
        t,
        cond,
        step_idx=None,
        neg_cond=None,
        cfg_strength: float = 0.0,
        cfg_interval=(0.0, 1.0),
        **kwargs,
    ):
        """cond 是 ``[K, T, C]``，逐 slice forward 后加权。"""
        assert cond.shape[0] == K, f"cond batch {cond.shape[0]} != K={K}"

        # 1) K 次 conditional forward + 加权融合（绕过 CFG mixin）
        pred = None
        for i, w in enumerate(weights_norm):
            if w < 1e-6:
                continue
            pi = FlowEulerSampler._inference_model(
                self, model, x_t, t, cond[i:i + 1], step_idx, **kwargs
            )
            pred = pi * w if pred is None else pred + pi * w

        # 2) CFG（单次 uncond forward），遵循 guidance-interval 语义
        if apply_cfg and neg_cond is not None and cfg_strength > 0:
            in_interval = cfg_interval[0] <= t <= cfg_interval[1]
            if in_interval:
                neg_pred = FlowEulerSampler._inference_model(
                    self, model, x_t, t, neg_cond, step_idx, **kwargs
                )
                pred = (1 + cfg_strength) * pred - cfg_strength * neg_pred

        return pred

    sampler._inference_model = _new_inference_model.__get__(sampler, type(sampler))
    try:
        yield
    finally:
        sampler._inference_model = old_infer
