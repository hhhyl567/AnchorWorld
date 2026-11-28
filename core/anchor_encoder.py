"""
Anchor Encoder —— 把每个锚点场景（PIL 图像 or prompt→FLUX 出图）编码成
可复用的 DINOv2 cond tensor + 可选的 SLAT init cache。

在整个 pipeline 里的位置：
    (image/prompt) → anchor_encoder → {cond, coords, slat_init} 写盘 → per-tile morph

关键 invariant：
- 每个 anchor 只编码一次，结果写盘 (`cache_dir/<id>/`)，跨 run 复用
- cond tensor shape: (1, 1370, 1024) for DINOv2-L on 518x518 input
- slat_init / coords 可选：若开 `run_solo=True`，会跑一次单-cond full pass
  并保存中间产物，之后 anchor tile 可以直接复用而不再采样

复用点：
- pipeline.preprocess_image, pipeline.get_cond（TRELLIS）
- pipeline.sample_sparse_structure / sample_slat 走一次单-cond baseline
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PIL import Image

from . import _env  # noqa: F401
from . import slat_utils


def _load_image(item: dict) -> Image.Image:
    """从 anchor config 里拿 PIL.Image。支持已在内存里的 PIL 或路径字符串。

    强制 RGBA：TRELLIS `preprocess_image` 检查 alpha 决定是否走 rembg。若能
    构造出真实 alpha 通道（P/RGBA），就跳过 rembg —— 我们把非 RGBA 的都
    convert('RGBA')，若 alpha 全 255 再补一层 bbox 白底粗抠（PIL only）。
    """
    if "image" in item and item["image"] is not None:
        img = item["image"]
        if isinstance(img, str):
            img = Image.open(img)
        # P → RGBA: PIL 会保留 palette 里的透明度作为 alpha
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        return img
    raise ValueError(f"anchor {item.get('id')} 没有 image 字段（prompt 类需由 anchor_generator 先出图）")


def encode_anchors_to_cache(
    pipeline: Any,
    anchor_configs: list[dict],
    cache_dir: str,
    seed: int = 42,
    run_solo: bool = False,
    solo_formats: tuple[str, ...] = ("gaussian",),
    solo_sampler_params: dict | None = None,
) -> dict[str, dict]:
    """把 anchor_configs 里每个 anchor 编码成 cache。

    Args:
        pipeline: TRELLIS/MorphAny3D 的 TrellisImageTo3DPipeline 实例（已 cuda）
        anchor_configs: 每项形如
            {"id": "nw", "position": [0, 0],
             "image": PIL.Image | "path/to/img.png",
             "label": "anime"}
            （prompt 类 anchor 应先由 anchor_generator 转成 image 字段）
        cache_dir: 缓存目录；每个 anchor 存 `cache_dir/<id>/`
        seed: 采样种子
        run_solo: 是否为每个 anchor 跑一次单-cond full pipeline，产出 slat_init + coords + gaussian_ply
        solo_formats: run_solo=True 时的输出格式
        solo_sampler_params: 覆盖 sparse_structure / slat sampler params

    Returns:
        {anchor_id: {"cache_dir": str, "cond": dict, "coords": Tensor|None,
                     "slat_init": Tensor|None, "image": PIL.Image, "meta": dict}}
    """
    import torch

    cache_dir = str(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    results: dict[str, dict] = {}

    for cfg in anchor_configs:
        aid = cfg["id"]
        anchor_cache = slat_utils.cache_dir_for(cache_dir, aid)
        cond_file = Path(anchor_cache) / "cond.pt"

        img = _load_image(cfg)
        # TRELLIS preprocess: RGBA → white-bg RGB, resize to 518
        img_pre = pipeline.preprocess_image(img)

        # 若 cache 已存在且未要求 run_solo，跳过重编码
        if cond_file.exists() and not run_solo:
            loaded = slat_utils.load_anchor_cache(anchor_cache, device=pipeline.device if hasattr(pipeline, "device") else "cuda")
            results[aid] = {
                "cache_dir": anchor_cache,
                "cond": loaded["cond"],
                "coords": loaded["coords"],
                "slat_init": loaded["slat_init"],
                "image": img_pre,
                "meta": loaded["meta"] or {},
            }
            continue

        with torch.no_grad():
            cond = pipeline.get_cond([img_pre])
            cond["neg_cond"] = cond["neg_cond"][:1]

        coords_tensor = None
        slat_init_feats = None

        if run_solo:
            torch.manual_seed(seed)
            ss_params = (solo_sampler_params or {}).get("sparse_structure", {})
            slat_params = (solo_sampler_params or {}).get("slat", {})
            with torch.no_grad():
                coords_tensor = pipeline.sample_sparse_structure(cond, 1, ss_params)
                slat = pipeline.sample_slat(cond, coords_tensor, slat_params)
                # 保存 anchor 的最终 Gaussian，anchor tile 直接复用
                outputs = pipeline.decode_slat(slat, list(solo_formats))
                if "gaussian" in outputs:
                    g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
                    g.save_ply(os.path.join(anchor_cache, "solo.ply"))

        meta = {
            "id": aid,
            "position": cfg.get("position"),
            "label": cfg.get("label"),
            "seed": seed,
            "run_solo": run_solo,
        }
        slat_utils.save_anchor_cache(
            anchor_cache,
            cond_dict=cond,
            slat_init=slat_init_feats,
            coords=coords_tensor,
            meta=meta,
            preview=img_pre,
        )

        results[aid] = {
            "cache_dir": anchor_cache,
            "cond": {k: v for k, v in cond.items()},
            "coords": coords_tensor,
            "slat_init": slat_init_feats,
            "image": img_pre,
            "meta": meta,
        }

    return results


def _prompt_preview_image(prompt: str, label: str, width: int = 512, height: int = 512):
    """Simple text card for Lab / debug (text anchors have no reference photo)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGBA", (width, height), (24, 28, 36, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 8, width - 8, height - 8), outline=(94, 177, 255, 255), width=2)
    title = f"[text] {label}"
    body = prompt.strip()
    if len(body) > 220:
        body = body[:217] + "..."
    y = 36
    draw.text((20, y), title, fill=(94, 177, 255, 255))
    y += 28
    words = body.split()
    line, lines = [], []
    for w in words:
        trial = " ".join(line + [w])
        if len(trial) > 42:
            lines.append(" ".join(line))
            line = [w]
        else:
            line.append(w)
    if line:
        lines.append(" ".join(line))
    for ln in lines[:10]:
        draw.text((20, y), ln, fill=(232, 236, 244, 255))
        y += 22
    return img


def encode_text_anchors_to_cache(
    pipeline: Any,
    anchor_configs: list[dict],
    cache_dir: str,
    seed: int = 42,
    run_solo: bool = False,
    solo_formats: tuple[str, ...] = ("gaussian",),
    solo_sampler_params: dict | None = None,
) -> dict[str, dict]:
    """Encode anchors from text prompts via TrellisTextTo3DPipeline.get_cond."""
    import torch

    cache_dir = str(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    results: dict[str, dict] = {}

    for cfg in anchor_configs:
        aid = cfg["id"]
        prompt = cfg.get("prompt") or cfg.get("text")
        if not prompt:
            raise ValueError(f"anchor {aid} 需要 prompt/text（text 模式）")
        anchor_cache = slat_utils.cache_dir_for(cache_dir, aid)
        cond_file = Path(anchor_cache) / "cond.pt"

        if cond_file.exists() and not run_solo:
            loaded = slat_utils.load_anchor_cache(
                anchor_cache, device=pipeline.device if hasattr(pipeline, "device") else "cuda"
            )
            results[aid] = {
                "cache_dir": anchor_cache,
                "cond": loaded["cond"],
                "coords": loaded["coords"],
                "slat_init": loaded["slat_init"],
                "prompt": prompt,
                "meta": loaded["meta"] or {},
            }
            continue

        with torch.no_grad():
            cond = pipeline.get_cond([prompt])
            cond["neg_cond"] = cond["neg_cond"][:1]

        coords_tensor = None
        slat_init_feats = None
        if run_solo:
            torch.manual_seed(seed)
            ss_params = (solo_sampler_params or {}).get("sparse_structure", {})
            slat_params = (solo_sampler_params or {}).get("slat", {})
            with torch.no_grad():
                coords_tensor = pipeline.sample_sparse_structure(cond, 1, ss_params)
                slat = pipeline.sample_slat(cond, coords_tensor, slat_params)
                outputs = pipeline.decode_slat(slat, list(solo_formats))
                if "gaussian" in outputs:
                    g = outputs["gaussian"][0] if isinstance(outputs["gaussian"], list) else outputs["gaussian"]
                    g.save_ply(os.path.join(anchor_cache, "solo.ply"))

        preview = _prompt_preview_image(prompt, cfg.get("label", aid))
        meta = {
            "id": aid,
            "position": cfg.get("position"),
            "label": cfg.get("label"),
            "prompt": prompt,
            "cond_mode": "text",
            "seed": seed,
            "run_solo": run_solo,
        }
        slat_utils.save_anchor_cache(
            anchor_cache,
            cond_dict=cond,
            slat_init=slat_init_feats,
            coords=coords_tensor,
            meta=meta,
            preview=preview,
        )
        results[aid] = {
            "cache_dir": anchor_cache,
            "cond": {k: v for k, v in cond.items()},
            "coords": coords_tensor,
            "slat_init": slat_init_feats,
            "prompt": prompt,
            "meta": meta,
        }
    return results
