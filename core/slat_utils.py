"""
SLAT Utils —— SLAT 相关的杂项工具：加载/保存 anchor cache、.ply→.splat 转换等。

Cache 格式约定（与 MorphAny3D 兼容 + 我们扩展的字段）：
    <cache_dir>/<anchor_id>/
        cond.pt         # {"cond": Tensor[1,T,C], "neg_cond": Tensor[1,T,C]}
        slat_init.pt    # Tensor[N, C_in]  —— sparse noise feats (可选)
        coords.pt       # Tensor[N, 4]     —— sparse coords (可选)
        meta.json       # {seed, label, position, image_path}
        preview.png     # 预处理后的锚点图，用于 debug

复用点：
- Base_code/MorphAny3D/trellis/pipelines/trellis_image_to_3d.py L358 —— 官方 slat_init.pt / coords.pt 格式
- Base_code/TRELLIS/trellis/representations/gaussian/gaussian_model.py 的 save_ply
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any


def cache_dir_for(cache_root: str, anchor_id: str) -> str:
    d = os.path.join(cache_root, anchor_id)
    os.makedirs(d, exist_ok=True)
    return d


def save_anchor_cache(cache_dir: str, cond_dict: dict, slat_init=None, coords=None, meta: dict | None = None, preview=None) -> None:
    """把 anchor 的所有产物保存到 cache_dir。

    Args:
        cache_dir: 目标目录（会 mkdir -p）
        cond_dict: {"cond": Tensor, "neg_cond": Tensor}，to CPU 后保存
        slat_init: Tensor 或 None
        coords: Tensor 或 None
        meta: 元信息 dict，写入 meta.json
        preview: PIL.Image 或 None，保存为 preview.png
    """
    import torch

    os.makedirs(cache_dir, exist_ok=True)
    cond_cpu = {k: (v.detach().cpu() if hasattr(v, "detach") else v) for k, v in cond_dict.items()}
    torch.save(cond_cpu, os.path.join(cache_dir, "cond.pt"))
    if slat_init is not None:
        torch.save(slat_init.detach().cpu(), os.path.join(cache_dir, "slat_init.pt"))
    if coords is not None:
        torch.save(coords.detach().cpu(), os.path.join(cache_dir, "coords.pt"))
    if meta is not None:
        with open(os.path.join(cache_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    if preview is not None:
        preview.save(os.path.join(cache_dir, "preview.png"))


def load_anchor_cache(cache_dir: str, device: str = "cuda") -> dict[str, Any]:
    """加载 anchor cache 到指定 device。

    Returns:
        {"cond": {"cond":..,"neg_cond":..}, "slat_init":Tensor|None,
         "coords":Tensor|None, "meta":dict|None}
    """
    import torch

    p = Path(cache_dir)
    if not (p / "cond.pt").exists():
        raise FileNotFoundError(f"anchor cache 缺失 cond.pt: {cache_dir}")
    # weights_only=False：cond.pt 是我们自己写的 dict[str, Tensor]，不是不可信来源。
    # 显式传参消除 torch>=2.4 的 FutureWarning（未来 default 会 flip 到 True）。
    cond = torch.load(p / "cond.pt", map_location=device, weights_only=False)
    slat_init = torch.load(p / "slat_init.pt", map_location=device, weights_only=False) if (p / "slat_init.pt").exists() else None
    coords = torch.load(p / "coords.pt", map_location=device, weights_only=False) if (p / "coords.pt").exists() else None
    meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else None
    return {"cond": cond, "slat_init": slat_init, "coords": coords, "meta": meta}


def ply_to_splat(ply_path: str, splat_path: str) -> None:
    """把 3DGS .ply 转成 antimatter15/splat 的 .splat 格式（32 bytes/点）。

    格式：xyz(3×f32=12B) + scale(3×f32=12B) + rgba(4×u8=4B) + rot(4×u8=4B)。
    - color = SH0 * SH_C0 + 0.5，clamp 到 [0,1]
    - alpha = sigmoid(opacity)
    - scale = exp(log_scale)
    - rot = normalize(quat)，再量化 (q*128+128) 到 u8
    """
    import numpy as np
    from plyfile import PlyData

    SH_C0 = 0.28209479177387814
    ply = PlyData.read(ply_path)
    v = ply["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    scale = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    scale = np.exp(scale)
    opacity = 1.0 / (1.0 + np.exp(-v["opacity"].astype(np.float32)))
    rgb = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32) * SH_C0 + 0.5
    rgb = np.clip(rgb, 0.0, 1.0)
    rgba = np.concatenate([rgb, opacity[:, None]], axis=1)
    rgba_u8 = np.clip(rgba * 255, 0, 255).astype(np.uint8)

    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    rot_norm = rot / (np.linalg.norm(rot, axis=1, keepdims=True) + 1e-9)
    rot_u8 = np.clip(rot_norm * 128 + 128, 0, 255).astype(np.uint8)

    # 按透明度 * scale 体积排序 —— antimatter15/splat 依此显示顺序
    importance = opacity * np.prod(scale, axis=1)
    order = np.argsort(-importance)
    xyz, scale, rgba_u8, rot_u8 = xyz[order], scale[order], rgba_u8[order], rot_u8[order]

    with open(splat_path, "wb") as f:
        for i in range(xyz.shape[0]):
            f.write(struct.pack("3f", *xyz[i]))
            f.write(struct.pack("3f", *scale[i]))
            f.write(rgba_u8[i].tobytes())
            f.write(rot_u8[i].tobytes())
