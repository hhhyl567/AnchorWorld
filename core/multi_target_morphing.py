"""
Multi-Target Morphing —— K-target 版本的 MorphAny3D `run_morphing`。

流程（两阶段）：
    1) Sparse Structure 阶段：在 uncond 噪声上跑 k_cond_sampler 得到共享 coords
       所有 K 次 forward 用同一份 x_t.coords → sparse conv 一致（见 pitfall #1）
    2) SLAT 阶段：在 stage 1 的 coords 上跑 k_cond_sampler 得到 latent feats
    3) decode_slat → Gaussian representation

MVP flag 设置：
- ss_mca_flag, slat_mca_flag, ss_tfsa_flag, slat_tfsa_flag 全 False
- 依赖 pred-level blending 而非 attention-level（MCA/TFSA pairwise-only 限制）
- oc_flag=True 供参考，MVP 里其实用不到（未走 morphing_params 分支）
"""

from __future__ import annotations

from typing import Any

from . import _env  # noqa: F401
from .k_cond_sampler import inject_sampler_k_target, stack_conds


def run_k_target_morphing(
    pipeline: Any,
    anchor_caches: dict,
    anchor_ids: list[str],
    weights: list[float],
    morphing_params: dict,
    seed: int,
    save_path: str,
    name: str,
    formats: tuple = ("gaussian",),
    bg_color: tuple = (1.0, 1.0, 1.0),
) -> dict:
    """对一个 tile 位置跑 K-target morphing，产出 3D Gaussian。

    Args:
        pipeline: MorphAny3D pipeline (cuda)
        anchor_caches: from `anchor_encoder.encode_anchors_to_cache`
        anchor_ids: 参与的 anchor id 列表（K 个）
        weights: 与 anchor_ids 一一对应，sum=1
        morphing_params: {
            "sparse_structure_steps": int, "slat_steps": int,
            "cfg_strength": float, "flags": {"oc_flag":..., ...},
        }
        seed: 采样种子
        save_path: 输出目录（会写 mesh.ply）
        name: 本 tile 标识（用于 log）
        formats: MVP 只需 ("gaussian",)
        bg_color: 背景色（decode 时用）

    Returns:
        {"gaussian": Gaussian, "slat": SparseTensor, "save_path": save_path,
         "coords": Tensor}
    """
    import os

    import torch

    os.makedirs(save_path, exist_ok=True)
    assert len(anchor_ids) == len(weights) and len(anchor_ids) > 0

    # 把每个 anchor 的 cond 移到 pipeline.device 并堆叠
    device = pipeline.device
    cond_dicts = []
    for aid in anchor_ids:
        c = anchor_caches[aid]["cond"]
        cond_dicts.append({"cond": c["cond"].to(device), "neg_cond": c["neg_cond"].to(device)})
    merged_cond = stack_conds(cond_dicts)

    ss_steps = int(morphing_params.get("sparse_structure_steps", 25))
    slat_steps = int(morphing_params.get("slat_steps", 25))
    cfg_strength = float(morphing_params.get("cfg_strength", 3.5))

    ss_params = {"steps": ss_steps, "cfg_strength": cfg_strength}
    slat_params = {"steps": slat_steps, "cfg_strength": cfg_strength}

    torch.manual_seed(seed)

    # Stage 1: sparse structure —— K forward 加权
    with inject_sampler_k_target(pipeline, "sparse_structure_sampler", weights, apply_cfg=True):
        coords = pipeline.sample_sparse_structure(merged_cond, num_samples=1, sampler_params=ss_params)

    # Stage 2: SLAT —— coords 已固定，K forward 加权 denoise feats
    with inject_sampler_k_target(pipeline, "slat_sampler", weights, apply_cfg=True):
        slat = pipeline.sample_slat(merged_cond, coords, slat_params)

    outputs = pipeline.decode_slat(slat, list(formats))

    # 落盘
    if "gaussian" in outputs:
        g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
        g.save_ply(os.path.join(save_path, "mesh.ply"))

    return {
        "gaussian": outputs.get("gaussian"),
        "slat": slat,
        "coords": coords,
        "save_path": save_path,
        "name": name,
    }
