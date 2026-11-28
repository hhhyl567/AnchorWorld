"""TopoField（L1）：全局连续元素的确定性条件场 + 管状羽化（training-free）。

与 ``core/topology_cond.py``（每窗 CLIP-vision 编码）的区别：
    本模块不依赖窗口对地图的"视觉理解"，而是把类别地图解析成丝网络带掩膜，
    在**世界坐标**上生成软权重场 ``w_f(x) ∈ [0,1]``（带心 = 1，带外羽化到 0）。
    每类连续元素配一句 text prompt，编码成与 anchor 同规格的 cond，作为 Eq.4
    之外的"连续元素通道"。采样速度在带内做确定性凸混合：

        v(x) = (1 − w_f(x)) · v_world(x) + w_f(x) · v_f(x)

同一世界点在任意窗口拿到的权重和条件**数学上相同**，消除 §0.21 的
"逐窗选模式"；共享 latent 因而沿整条丝网络长成连续带。多类别（道路 /
河流 / …）按颜色匹配地图；白色为背景。

地图 → 世界的映射：地图方形覆盖平面世界 ``[0, S] × [0, S]``；``flip_y``
时世界 y 反向，使图顶对应 ``top`` 预览上方（grid iy 大端）。
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
from PIL import Image

# 常用颜色名 → RGB（0–1）
_NAMED_COLORS = {
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "blue": (0.0, 0.0, 1.0),
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 0.6, 0.0),
}


def _resolve_color(spec: Any) -> np.ndarray:
    """Color spec (name or RGB list) → float RGB array in [0,1]."""
    if isinstance(spec, str):
        key = spec.lower()
        if key not in _NAMED_COLORS:
            raise ValueError(f"unknown color name {spec!r}; use one of {sorted(_NAMED_COLORS)}")
        return np.asarray(_NAMED_COLORS[key], dtype=np.float64)
    rgb = np.asarray(spec, dtype=np.float64).reshape(3)
    if rgb.max() > 1.5:  # 0–255 input
        rgb = rgb / 255.0
    return rgb.clip(0.0, 1.0)


def parse_filament_map(
    image_path: str,
    classes: Sequence[dict],
    *,
    feather_frac: float = 0.012,
    color_tol: float = 0.25,
) -> dict:
    """Parse a labeled filament map into per-class soft weight images.

    Args:
        image_path: map image; background is white.
        classes: per-class dicts ``{"name", "color", "prompt"}``. ``color`` may
            be a name or RGB (0–255 or 0–1). Overlapping classes are allowed.
        feather_frac: outside-band feather width as a fraction of the map edge.
        color_tol: mean-channel distance threshold for color membership.

    Returns:
        ``{"size": (W,H), "weights": [H,W float], "classes": [resolved dict]}``.
        Weight is 1 inside the band and fades linearly to 0 across the feather.
    """
    from scipy.ndimage import distance_transform_edt

    if not classes:
        raise ValueError("topo_field requires at least one class")
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float64) / 255.0  # [H,W,3]
    h, w = arr.shape[:2]
    feather_px = max(1.0, float(feather_frac) * max(h, w))

    weights = []
    resolved = []
    for cls in classes:
        target = _resolve_color(cls.get("color", "black"))
        dist_c = np.mean(np.abs(arr - target[None, None, :]), axis=-1)
        band = dist_c <= float(color_tol)
        if not bool(band.any()):
            print(f"[topo_field] warning: class {cls.get('name')!r} matched no pixels")
        # Distance (px) from each outside pixel to the band.
        out_dist = distance_transform_edt(~band)
        soft = np.where(band, 1.0, np.clip(1.0 - out_dist / feather_px, 0.0, 1.0))
        weights.append(soft.astype(np.float32))
        resolved.append(
            {
                "name": str(cls.get("name", "filament")),
                "color": target.tolist(),
                "appearance": cls.get("appearance", target.tolist()),
                "prompt": cls.get("prompt"),
                "image": cls.get("image"),
                "image_mode": cls.get("image_mode"),
                "image_stage": cls.get("image_stage"),
                "by_anchor": cls.get("by_anchor"),
            }
        )

    return {"size": (w, h), "weights": weights, "classes": resolved, "image": image_path}


class FilamentField:
    """Sample per-class filament weights at world planar points.

    The square map covers the planar world ``[0, extent] × [0, extent]``.
    """

    def __init__(self, parsed: dict, *, extent: float, flip_y: bool = True):
        self.extent = float(extent)
        self.flip_y = bool(flip_y)
        self.size = parsed["size"]  # (W,H)
        self.weights = parsed["weights"]
        self.classes = parsed["classes"]
        if self.extent <= 0:
            raise ValueError("extent must be > 0")

    def _world_to_pixel(self, planar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(planar, dtype=np.float64)
        frac = np.clip(p / self.extent, 0.0, 1.0)
        u = frac[..., 0] * (self.size[0] - 1)
        if self.flip_y:
            v = (1.0 - frac[..., 1]) * (self.size[1] - 1)
        else:
            v = frac[..., 1] * (self.size[1] - 1)
        return u, v

    def at_points(self, planar: np.ndarray) -> np.ndarray:
        """Weights ``[N, F]`` at world planar points (bilinear)."""
        from scipy.ndimage import map_coordinates

        u, v = self._world_to_pixel(planar)
        out = np.stack(
            [
                map_coordinates(w, [v, u], order=1, mode="nearest")
                for w in self.weights
            ],
            axis=-1,
        )
        return out.astype(np.float32)

    def on_grid(self, grid0: np.ndarray, grid1: np.ndarray) -> np.ndarray:
        """Weights ``[G0, G1, F]`` at meshgrid coordinate arrays."""
        planar = np.stack(np.broadcast_arrays(grid0, grid1), axis=-1)
        return self.at_points(planar.reshape(-1, 2)).reshape(*grid0.shape, -1)

    def save_debug_overlay(self, out_path: str) -> None:
        """Draw the parsed soft bands on white, for cache/debug inspection."""
        vis = np.ones((self.size[1], self.size[0], 3), dtype=np.float32)
        for soft, cls in zip(self.weights, self.classes):
            col = np.asarray(cls["color"], dtype=np.float32)
            vis = vis * (1.0 - soft[..., None]) + col[None, None] * soft[..., None]
        Image.fromarray((vis.clip(0, 1) * 255).astype(np.uint8)).save(out_path)


def skeleton_distance_weights(
    image_path: str,
    target_color: Any,
    planar: np.ndarray,
    *,
    extent: float,
    flip_y: bool = True,
    half_width: float,
    shoulder: float,
    color_tol: float = 0.25,
    width_from_ink: bool = False,
    width_scale: float = 1.0,
    min_half_width: float = 0.0,
) -> np.ndarray:
    """Filament weight from distance to the band skeleton, independent of ink.

    The band is skeletonized and the soft weight is 1 within ``half_width``
    world VOXELS of the skeleton, then ramps linearly to 0 across
    ``shoulder`` voxels. ``planar`` is given in world units over the square
    map ``[0, extent] × [0, extent]``.

    ``width_from_ink=True`` 时用**墨迹局部半宽**替代全局 ``half_width``：
    带掩膜距离变换在骨架处的值（最近骨架像素逐像素传播）× ``width_scale``。
    图上画多粗 3D 就多粗，可画粗细渐变的带。与类别无关。
    ``min_half_width``（体素）给墨迹半宽加下限：亚体素细线的带芯在
    64 体素/单元的复合网格上不可分辨，会造成几何复合为空而外观照常染色的
    错配（demo12 细段白岛，2026-10-15 诊断）；建议 ≥2.5。0 = 不加下限。

    Returns:
        ``[N]`` float32 weights in [0,1].
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates
    from skimage.morphology import skeletonize

    arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float64) / 255.0
    h, w = arr.shape[:2]
    target = _resolve_color(target_color)
    band = np.mean(np.abs(arr - target[None, None, :]), axis=-1) <= float(color_tol)
    skel = skeletonize(band)
    d_px, skel_idx = distance_transform_edt(~skel, return_indices=True)
    # Map pixels per world voxel: the map edge covers `extent` world units,
    # each world unit spans 64 voxels. The /64 is the voxel resolution.
    px_per_wvox = (max(h, w) / float(extent)) / 64.0
    d_wvox = d_px / px_per_wvox
    if width_from_ink:
        # 墨迹局部半宽（像素）：带掩膜距离变换在最近骨架像素处的值
        ink_hw_px = distance_transform_edt(band)
        hw_wvox = ink_hw_px[skel_idx[0], skel_idx[1]] / px_per_wvox * float(width_scale)
        if min_half_width > 0.0:
            hw_wvox = np.maximum(hw_wvox, float(min_half_width))
    else:
        hw_wvox = float(half_width)
    w_img = np.clip(
        1.0 - (d_wvox - hw_wvox) / float(shoulder), 0.0, 1.0
    )

    p = np.asarray(planar, dtype=np.float64)
    frac = np.clip(p / float(extent), 0.0, 1.0)
    u = frac[..., 0] * (w - 1)
    if flip_y:
        v = (1.0 - frac[..., 1]) * (h - 1)
    else:
        v = frac[..., 1] * (h - 1)
    w0 = map_coordinates(w_img, [v, u], order=1, mode="nearest")
    return np.clip(w0, 0.0, 1.0).astype(np.float32)


_CLIP_VISION_CACHE: dict = {}


def encode_image_cond(
    image_path: str,
    *,
    device,
    mode: str = "patch",
    ref: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """CLIP 图像塔编码参考图为 cond token 序列。

    text-xlarge 的 SLAT/SS DiT 条件通道是 CLIP ViT-L/14 文本塔
    （cond_channels=768，文本 cond = [1,77,768] last_hidden_state）。
    图像塔 last_hidden_state 是 1024 维，须过 **visual_projection**
    （CLIP 联合空间投影）降到 768 维后进同一 cond 槽位。

    mode：
    - ``patch``：逐 patch token 投影 [1,257,768]（原始行为）。
    - ``cls``：只取 CLS token [1,1,768]（全局语义单向量）。
    - ``norm``：patch token 按 ``ref``（文本 cond）的全局均值/方差
      z-score 标准化——实测图像 token L2 范数 ~9 而文本 ~28-37，
      直接注入属 OOD；标准化后分布对齐文本 cond 流形。``ref`` 通常取
      null-text cond（普适、无需额外 prompt）。
    """
    import torch
    from transformers import CLIPModel, CLIPImageProcessor

    from .trellis_text import CLIP_LOCAL_DIR

    if mode not in ("patch", "cls", "norm"):
        raise ValueError(f"unknown image cond mode: {mode}")
    if mode == "norm" and ref is None:
        raise ValueError("image cond mode 'norm' requires a text cond ref")

    if "model" not in _CLIP_VISION_CACHE:
        src = CLIP_LOCAL_DIR
        if not os.path.isfile(os.path.join(src, "model.safetensors")):
            raise FileNotFoundError(f"CLIP 权重缺失: {src}")
        _CLIP_VISION_CACHE["processor"] = CLIPImageProcessor.from_pretrained(src)
        _CLIP_VISION_CACHE["model"] = CLIPModel.from_pretrained(src).cuda().eval()
    proc = _CLIP_VISION_CACHE["processor"]
    model = _CLIP_VISION_CACHE["model"]
    img = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        out = model.vision_model(**proc(img, return_tensors="pt").to("cuda"))
        feats = model.visual_projection(out.last_hidden_state)  # [1,257,1024]→[1,257,768]
    feats = feats.to(device)
    if mode == "cls":
        return feats[:, :1]
    if mode == "norm":
        return (feats - feats.mean()) / feats.std() * ref.std() + ref.mean()
    return feats


def build_class_cond_dict(pipeline, cls: dict, *, device) -> dict:
    """单个类的 ``{"cond","neg_cond"}`` — 类给 ``image`` 用图像 cond，否则文本。

    图像 cond 的 neg 侧沿用文本塔 null cond（CFG 负侧只依赖无条件先验）。
    geo_compose / dual_blend 的 class_conds 与 build_filament_conds 共用此入口，
    避免图像 cond 只通一路。

    类可用 ``image_mode`` 选图像 token 的注入形态（``patch`` 默认 /
    ``cls`` / ``norm`` 分布对齐 / ``mix`` 与 prompt 文本 token 拼接，
    ``mix`` 要求类同时给 ``prompt``）。

    类还可用 ``image_stage`` 做阶段解耦（demo19 结论：图像 cond 进 SS 会
    把 donor 几何/极性带崩，只留外观阶段吸收参考图色调）：
    - ``both``（默认）：SS donor 与 SLAT 外观都用图像 cond；
    - ``slat``：本函数（SS 侧）回退文本 prompt，图像 cond 只进 SLAT——
      要求类同时给 ``prompt``；
    - ``ss``：仅 SS 用图像 cond，SLAT 用文本（对称档位，完整性预留）。
    """
    image_stage = str(cls.get("image_stage") or "both")
    if image_stage not in ("both", "slat", "ss"):
        raise ValueError(f"unknown image_stage: {image_stage}")
    if cls.get("image") and image_stage != "slat":
        mode = str(cls.get("image_mode") or "patch")
        null = pipeline.get_cond([""])
        ref = null["cond"].to(device)
        if mode == "mix":
            prompt = cls.get("prompt")
            if not prompt:
                raise ValueError(
                    f"filament class {cls.get('name')!r}: image_mode 'mix' requires a prompt"
                )
            rc = pipeline.get_cond([prompt])
            img = encode_image_cond(cls["image"], device=device, mode="norm", ref=ref)
            import torch

            cond = torch.cat([rc["cond"].to(device), img], dim=1)
        else:
            cond = encode_image_cond(cls["image"], device=device, mode=mode, ref=ref)
        neg = null["neg_cond"].to(device)
        return {"cond": cond, "neg_cond": neg}
    if cls.get("image") and not cls.get("prompt"):
        raise ValueError(
            f"filament class {cls.get('name')!r}: image_stage 'slat' requires a prompt"
            " (SS geometry stays text-driven; image only feeds SLAT appearance)"
        )
    rc = pipeline.get_cond([cls.get("prompt")])
    return {"cond": rc["cond"].to(device), "neg_cond": rc["neg_cond"].to(device)}


def build_filament_conds(pipeline, parsed: dict, *, device) -> list:
    """Encode each filament class cond ``[1,T,D]`` — 文本 prompt 或参考图。

    类配置给 ``image`` 时用 CLIP 图像塔编码参考图（768 维，与文本 cond 同槽位）；
    否则用 ``prompt`` 走文本塔。两者可混用（多类各自选择）。``image_mode``
    语义与 ``build_class_cond_dict`` 一致（patch/cls/norm/mix）；
    ``image_stage="ss"`` 时本函数（SLAT 外观侧）回退文本 prompt。
    """
    conds = []
    for cls in parsed["classes"]:
        image = cls.get("image")
        prompt = cls.get("prompt")
        image_stage = str(cls.get("image_stage") or "both")
        if image and image_stage == "ss":
            image = None
        if image:
            mode = str(cls.get("image_mode") or "patch")
            ref = None
            if mode in ("norm", "mix"):
                ref = pipeline.get_cond([""])["cond"].to(device)
            if mode == "mix":
                if not prompt:
                    raise ValueError(
                        f"filament class {cls.get('name')!r}: image_mode 'mix' requires a prompt"
                    )
                text_cond = pipeline.get_cond([prompt])["cond"].to(device)
                img = encode_image_cond(image, device=device, mode="norm", ref=ref)
                import torch

                conds.append(torch.cat([text_cond, img], dim=1))
                continue
            conds.append(encode_image_cond(image, device=device, mode=mode, ref=ref))
            continue
        if not prompt:
            # Modes such as "joint" supply only per-anchor prompts, no generic one.
            conds.append(None)
            continue
        cond = pipeline.get_cond([prompt])
        conds.append(cond["cond"].to(device))
    return conds


def save_filament_cache(out_dir: str, parsed: dict, field: FilamentField, conds: list) -> None:
    import torch

    cache_dir = os.path.join(out_dir, "cache", "filament")
    os.makedirs(cache_dir, exist_ok=True)
    for i, (cls, c) in enumerate(zip(parsed["classes"], conds)):
        if c is None:
            continue
        torch.save(c.detach().cpu(), os.path.join(cache_dir, f"cond_{i}_{cls['name']}.pt"))
    overlay = os.path.join(out_dir, "debug", "filament_field.png")
    os.makedirs(os.path.dirname(overlay), exist_ok=True)
    field.save_debug_overlay(overlay)


class OffsetField:
    """场平移包装（border_pad 外扩世界用）：在偏移坐标系中求值、出界归零。

    ``at_points(p) = base.at_points(p − offset)``；``p − offset`` 出
    ``[0, extent)²`` 时权重为 0——外扩 margin 不应继承边缘值（底层
    ``map_coordinates(mode="nearest")`` 会把边缘带的权重拖进 margin）。
    上界取开区间：extent 是世界尺寸，最后一个有效体素格点在
    extent − 1 体素；q == extent 是「世界外第一柱」，若按闭区间放行，
    最近邻采样会把边缘带复制到这一柱（demo40 河流出图口在 canonical
    x == world 处生成 18 根越界概念柱、provenance 索引越界）。
    任何实现 ``at_points`` 的场（FilamentField / DenseWeightField）都可被包。
    """

    def __init__(self, base, *, offset: float, extent: float):
        self.base = base
        self.offset = float(offset)
        self.extent = float(extent)

    def at_points(self, planar):
        p = np.asarray(planar, dtype=np.float64).reshape(-1, 2)
        q = p - self.offset
        inside = (q >= 0.0).all(axis=1) & (q < self.extent).all(axis=1)
        out = np.asarray(
            self.base.at_points(np.clip(q, 0.0, self.extent)), dtype=np.float32
        ).reshape(len(p), -1)
        out[~inside] = 0.0
        return out


class DenseWeightField:
    """``FilamentField`` 接口的稠密体素网格适配器（v9 geo_compose 概念 SS 用）。

    ``w_grid`` 是定义在世界体素格点 ``(x, y)``（平面单位 = 体素×1/64，与
    compose / SMC 打分**同一场**——compose 侧用 ``skeleton_distance_weights``
    在整数格点上求值得到）上的软权重。``at_points(planar)`` 取世界单位平面
    坐标（planar = 体素 × voxel_to_world），双线性采样，返回 ``[N,1]``，
    保证 SS 侧 mix 场与复合/打分场逐点一致（无二次重采样）。
    """

    def __init__(self, w_grid, *, voxel_to_world: float, w_power: float = 1.0):
        self.w_grid = np.asarray(w_grid, dtype=np.float64)
        if self.w_grid.ndim != 2:
            raise ValueError(f"w_grid must be [X,Y], got {self.w_grid.shape}")
        if voxel_to_world <= 0:
            raise ValueError("voxel_to_world must be > 0")
        self.voxel_to_world = float(voxel_to_world)
        self.w_power = float(w_power)

    def at_points(self, planar) -> np.ndarray:
        """``[N,2]`` 世界平面坐标 → ``[N,1]`` float32 权重。"""
        from scipy.ndimage import map_coordinates

        p = np.asarray(planar, dtype=np.float64).reshape(-1, 2) / self.voxel_to_world
        w0 = map_coordinates(
            self.w_grid, [p[:, 0], p[:, 1]], order=1, mode="nearest"
        )
        w = np.clip(w0, 0.0, 1.0)
        if self.w_power != 1.0:
            w = w ** self.w_power
        return w.reshape(-1, 1).astype(np.float32)
