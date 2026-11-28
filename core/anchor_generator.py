"""
Anchor Generator —— 从 prompt + 结构参考图 用 FLUX + ControlNet 生成锚点图像。
保证多个锚点共享结构（相机视角、场景 layout），只风格不同。

在整个 pipeline 里的位置：
    prompt + control_ref → anchor_generator → PIL.Image → anchor_encoder

关键 invariant：
- 4 个锚点用同一张 depth/canny map + 各自风格 prompt，输出结构一致
- 若无 control_ref，退化为纯 FLUX prompt（此时结构不一致，morphing 效果打折）
- 若 anchor_config 已提供 image，跳过本模块

依赖策略（软依赖，import 失败退到 fallback）：
- 优先：`diffusers` 里的 `FluxControlNetPipeline` + `Shakker-Labs/FLUX.1-dev-ControlNet-Depth`
- Fallback：Base_code/ControlNet + SD1.5（风格 fidelity 差点但依赖简单）
- 若都没有：抛 RuntimeError，让用户自己提供 image

复用点：
- Base_code/ControlNet/annotator/midas 抽 depth
- Base_code/ControlNet/annotator/canny 抽 canny
"""

from __future__ import annotations

import hashlib
import os
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from . import _env  # noqa: F401

STYLE_MODIFIERS = {
    "electronic": "electronic style, neon lights, cyberpunk, glowing circuit patterns, high-tech",
    "anime": "anime style, cel-shaded, vibrant colors, clean line art, studio ghibli aesthetic",
    "remote-sensing": "aerial satellite view, remote sensing imagery, high-resolution top-down, colored terrain",
    "medieval": "medieval fantasy style, stone brick buildings, wooden roofs, torch-lit, painted illustration",
}

# 与 pipeline/dry_run.py 共享的 label→RGB 色板。stub 分支和 dry-run 用同一份，
# 视觉上 prompt-anchor stub 图 与 dry-run 合成 tile 颜色一致，便于对比调试。
LABEL_COLORS: dict[str, tuple[float, float, float]] = {
    "electronic":     (0.15, 0.85, 1.00),  # cyan neon
    "anime":          (1.00, 0.55, 0.75),  # pink
    "remote-sensing": (0.30, 0.55, 0.25),  # olive
    "medieval":       (0.75, 0.55, 0.35),  # tan
}


def _label_color(label: str | None) -> tuple[float, float, float]:
    if label and label in LABEL_COLORS:
        return LABEL_COLORS[label]
    if not label:
        return (0.6, 0.6, 0.6)
    h = hashlib.md5(label.encode()).digest()
    return (h[0] / 255.0, h[1] / 255.0, h[2] / 255.0)


def _load_image(ref) -> Image.Image:
    if isinstance(ref, str):
        return Image.open(ref).convert("RGB")
    return ref.convert("RGB")


def _stub_anchor_image(
    prompt: str,
    style_label: str,
    width: int = 512,
    height: int = 512,
    seed: int = 42,
    control_reference: Optional[Image.Image | str] = None,
) -> Image.Image:
    """`SMW_ANCHOR_STUB=1` 时的 FLUX 替身。无网络/无 GPU 也能给下游一张
    "看得出风格"的图：中心圆按 label 主色，径向渐变到白，加对角噪声条纹增加
    结构变化让 TRELLIS encoder 不至于全看到纯色。

    输出 **RGBA**,alpha 从中心 255 径向线性衰减到边缘 ~0。这样 TRELLIS
    preprocess_image 会认为图片自带 alpha channel(非全 255)从而跳过 rembg
    下载 —— 在离线环境中 (无 github.com) 必须这么做。

    ``control_reference`` (Build18 新增): 若提供,拿它的 grayscale 作 depth 代理:
    - 用 depth 亮度调制 label color(depth 亮 = 前景,更饱和;depth 暗 = 背景,更灰)
    - alpha mask 用 depth 而不是径向,让**多个共享 control_reference 的 stub
      anchor 结构一致**(ControlNet 的核心 invariant)。四个 anchor 的
      silhouette 会重合,只是配色不同。
    - Build17 的纯径向 stub 让四角 anchor 结构完全独立 —— 与 ControlNet 意图
      正相反,TRELLIS 编码出的 slat 之间几乎没有对齐。

    与 pipeline/dry_run.py::_LABEL_COLORS 共用同一份色板 (见模块顶部 LABEL_COLORS)。
    """
    rgb = np.array(_label_color(style_label), dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cy, cx = height / 2, width / 2
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (min(width, height) / 2)

    depth = None
    if control_reference is not None:
        try:
            ref_img = _load_image(control_reference).convert("L").resize(
                (width, height), Image.BILINEAR
            )
            depth = np.asarray(ref_img, dtype=np.float32) / 255.0  # [H,W] in [0,1]
        except Exception:
            depth = None

    if depth is not None:
        # depth 越亮 = 越靠前,颜色越饱和;越暗 = 越远,fade 到浅灰
        # 引入 anchor-side 抖动让四张图有轻微差异(否则完全相同,失去 morph 意义)
        jitter = 0.05 * rng.standard_normal((height, width)).astype(np.float32)
        d = np.clip(depth + jitter, 0.0, 1.0)[..., None]
        base = d * rgb[None, None, :] + (1.0 - d) * np.array([0.85, 0.85, 0.85])
        # alpha 也跟 depth 走:前景 opaque, 背景透明 —— 四个 anchor silhouette 一致
        alpha_mask = np.clip(1.15 * depth - 0.05, 0.0, 1.0)
    else:
        # 无 control_reference:回到 Build17 的径向渐变
        alpha_color = np.clip(1.0 - 0.6 * r, 0.0, 1.0)[..., None]
        base = alpha_color * rgb[None, None, :] + (1 - alpha_color) * np.array([0.85, 0.85, 0.85])
        alpha_mask = np.clip(1.4 - 1.4 * r, 0.0, 1.0)  # r=0→1,r=1→0

    # 对角条纹:给 encoder 一点纹理
    stripes = 0.08 * np.sin(4 * np.pi * (yy + xx) / max(width, height))[..., None]
    # 噪声
    noise = 0.05 * rng.standard_normal((height, width, 1)).astype(np.float32)
    arr = np.clip(base + stripes + noise, 0.0, 1.0)
    rgb_u8 = (arr * 255).astype(np.uint8)

    alpha_u8 = (alpha_mask * 255).astype(np.uint8)
    rgba = np.concatenate([rgb_u8, alpha_u8[..., None]], axis=-1)
    img = Image.fromarray(rgba, mode="RGBA")
    # 中心贴 label 文字,便于人眼验证
    draw = ImageDraw.Draw(img)
    text = f"{style_label}\n[stub]"
    try:
        draw.text((width // 2 - 40, height // 2 - 8), text, fill=(0, 0, 0, 255))
    except Exception:
        pass
    return img


def extract_control_map(reference_rgb, control_type: str = "depth") -> Image.Image:
    """从 RGB 参考图抽取 control map（depth / canny / hed）。

    Args:
        reference_rgb: PIL 图像或路径
        control_type: "depth" | "canny" | "hed"

    Returns:
        control map PIL.Image（灰度伪彩）
    """
    if os.environ.get("SMW_ANCHOR_STUB"):
        # 无 midas / 无 depth-anything 权重时的替身：灰度图当 depth 用。
        # TRELLIS 只关心结构，灰度化的 luminance 已经近似 depth 的排序。
        return _load_image(reference_rgb).convert("L").convert("RGB")

    img = _load_image(reference_rgb)
    arr = np.asarray(img)

    if control_type == "depth":
        try:
            from annotator.midas import MidasDetector  # type: ignore
            detector = MidasDetector()
            depth, _ = detector(arr)
            return Image.fromarray(depth)
        except Exception:
            # Fallback：diffusers Depth-Anything
            try:
                from transformers import pipeline as hf_pipeline  # type: ignore
                pipe = hf_pipeline("depth-estimation", model="LiheYoung/depth-anything-small-hf")
                out = pipe(img)
                depth = out["depth"]
                return depth.convert("RGB")
            except Exception as e:
                raise RuntimeError(f"depth 抽取失败：ControlNet annotator 或 depth-anything 都不可用: {e}")
    elif control_type == "canny":
        try:
            from annotator.canny import CannyDetector  # type: ignore
            detector = CannyDetector()
            canny = detector(arr, 100, 200)
            return Image.fromarray(canny).convert("RGB")
        except Exception:
            import cv2

            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            canny = cv2.Canny(gray, 100, 200)
            return Image.fromarray(canny).convert("RGB")
    elif control_type == "hed":
        try:
            from annotator.hed import HEDdetector  # type: ignore
            detector = HEDdetector()
            hed = detector(arr)
            return Image.fromarray(hed).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"HED annotator 不可用: {e}")
    else:
        raise ValueError(f"未知 control_type: {control_type}")


def _build_prompt(prompt: str, style_label: str, *, raw: bool = False) -> str:
    if raw:
        return prompt.strip()
    mod = STYLE_MODIFIERS.get(style_label, style_label + " style")
    return f"{prompt}, {mod}, top-down isometric view, detailed, coherent scene layout"


def _load_flux_pipeline(cls, model_id: str, **kwargs):
    """加载 FLUX pipeline;先尝试 local_files_only=True (走 HF 缓存),再退到联网。
    网络不通时 (huggingface.co unreachable) 直接抛清晰错误,不悬挂。
    """
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except (OSError, FileNotFoundError) as e_local:
        try:
            return cls.from_pretrained(model_id, **kwargs)
        except Exception as e_net:
            hf_home = os.environ.get("HF_HOME", "~/.cache/huggingface")
            raise RuntimeError(
                f"FLUX pipeline '{model_id}' not cached locally and network fetch failed.\n"
                f"  local_files_only error: {e_local}\n"
                f"  network fetch error: {e_net}\n"
                f"Options: (a) SMW_ANCHOR_STUB=1 to use fallback stub, "
                f"(b) hf auth login && huggingface-cli download {model_id} --cache-dir {hf_home}."
            ) from e_net


def _load_flux_ctrl_model(cls, model_id: str, **kwargs):
    """同 _load_flux_pipeline,用于 FluxControlNetModel。"""
    return _load_flux_pipeline(cls, model_id, **kwargs)


def generate_anchor_image(
    prompt: str,
    style_label: str,
    control_reference: Optional[Image.Image | str] = None,
    control_type: str = "depth",
    seed: int = 42,
    width: int = 512,
    height: int = 512,
    num_steps: int = 25,
    guidance_scale: float = 3.5,
    controlnet_conditioning_scale: float = 0.6,
    model_id: str = "black-forest-labs/FLUX.1-dev",
    controlnet_id: str = "Shakker-Labs/FLUX.1-dev-ControlNet-Depth",
    raw_prompt: bool = False,
) -> Image.Image:
    """调 FLUX + ControlNet 生成结构一致、风格特定的锚点图像。

    Args:
        prompt: 内容描述
        style_label: 风格标签（"electronic" | "anime" | "remote-sensing" | "medieval"）
        control_reference: RGB 参考图 or 已抽好的 control map；None 则退化为纯 FLUX
        control_type: 抽取类型（若 control_reference 是 RGB）
        seed, width, height, num_steps, guidance_scale: FLUX 采样参数
        controlnet_conditioning_scale: ControlNet 引导强度
        model_id, controlnet_id: HuggingFace 模型 ID

    Returns:
        PIL.Image 尺寸 (width, height)
    """
    if os.environ.get("SMW_ANCHOR_STUB"):
        # FLUX / diffusers 都不 import,更不去下权重。
        # Build18: 若给了 control_reference,stub 会用它作 depth 代理,让共享
        # control_reference 的多个 anchor 结构一致(silhouette 重合,只是配色不同)。
        return _stub_anchor_image(prompt, style_label, width, height, seed,
                                   control_reference=control_reference)

    import torch

    full_prompt = _build_prompt(prompt, style_label, raw=raw_prompt)
    generator = torch.Generator("cuda").manual_seed(int(seed))

    # 有 control_reference：走 FluxControlNetPipeline
    if control_reference is not None:
        try:
            from diffusers import FluxControlNetPipeline  # type: ignore
            from diffusers.models import FluxControlNetModel  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "需要 diffusers>=0.30 for FluxControlNetPipeline；请 pip install -U diffusers"
            ) from e

        # control 图预处理
        if isinstance(control_reference, str) and os.path.exists(control_reference):
            ctrl_img = Image.open(control_reference).convert("RGB")
        elif isinstance(control_reference, Image.Image):
            ctrl_img = control_reference.convert("RGB")
        else:
            raise ValueError("control_reference 类型不支持")

        # 若 ctrl_img 看起来是 RGB 摄影原图（非 depth/canny），先抽 control map
        # 简单启发：控制类型不是 "depth"/"canny" 时假设已经是 map
        if control_type in ("depth", "canny", "hed"):
            # heuristic：若 3 通道且 std 差异大 → 是原图，需要抽
            arr = np.asarray(ctrl_img)
            if arr.ndim == 3 and arr.shape[-1] == 3:
                # 若 3 channel 完全相等（灰度伪彩），跳过抽取
                if not (arr[..., 0] == arr[..., 1]).all() or not (arr[..., 1] == arr[..., 2]).all():
                    ctrl_img = extract_control_map(ctrl_img, control_type)
        ctrl_img = ctrl_img.resize((width, height), Image.BILINEAR)

        cn = _load_flux_ctrl_model(FluxControlNetModel, controlnet_id, torch_dtype=torch.bfloat16)
        pipe = _load_flux_pipeline(
            FluxControlNetPipeline, model_id, controlnet=cn, torch_dtype=torch.bfloat16
        )
        pipe.to("cuda")

        out = pipe(
            prompt=full_prompt,
            control_image=ctrl_img,
            controlnet_conditioning_scale=controlnet_conditioning_scale,
            width=width,
            height=height,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
        return out

    # 无 control_reference：纯 FLUX
    try:
        from diffusers import FluxPipeline  # type: ignore
    except ImportError as e:
        raise RuntimeError("需要 diffusers>=0.30 for FluxPipeline") from e

    pipe = _load_flux_pipeline(FluxPipeline, model_id, torch_dtype=torch.bfloat16)
    try:
        pipe.enable_model_cpu_offload()
    except Exception:
        pipe.to("cuda")
    out = pipe(
        prompt=full_prompt,
        width=width,
        height=height,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    ).images[0]
    try:
        del pipe
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return out
