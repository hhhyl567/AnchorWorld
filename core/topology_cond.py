"""
Topology control —— 语义拓扑图 → 每窗口视觉条件 token（training-free）。

与文本版 TRELLIS 对齐的关键选择：
    文本 flow 模型的 cross-attention ``to_kv`` 吃的是 **CLIP** 联合空间（768 维，
    来自 ``clip-vit-large-patch14`` 文本塔的 last_hidden_state）。因此拓扑图不能
    走 DINO（1024 维、另一套流形），而要用**同一个 CLIP checkpoint 的视觉塔**：
    vision_model → last_hidden_state（1024）→ 自带的 ``visual_projection``（1024→768）。
    ``visual_projection`` 是 CLIP 预训练权重，零新增参数、零训练，输出与文本 token
    同维、同联合空间，可直接在 cross-attn 的 context 维 concat / add。

每个 window 从覆盖整个世界的语义拓扑图上，按其平面体素 footprint 裁一块方形，
CLIP 预处理到 224²，编码成 ``[P, 768]`` patch token（去 CLS，P=16*16=256）。

注意：这里复用的 CLIP 与 pipeline.text_cond_model 是同一目录的同一份权重，
保证"拓扑视觉编码器 == TRELLIS 条件编码器家族"的一致性。
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .trellis_text import CLIP_LOCAL_DIR


def _topo_signature(image_path: str) -> dict:
    """Cheap fingerprint so a swapped-in map invalidates the cache."""
    h = hashlib.sha256()
    st = os.stat(image_path)
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": os.path.abspath(image_path), "size_bytes": st.st_size, "sha256": h.hexdigest()}


def _window_crop_box(
    win: Any,
    world_voxel: tuple[int, int, int],
    planar_axes: tuple[int, int],
    img_w: int,
    img_h: int,
    flip_y: bool,
) -> tuple[float, float, float, float]:
    """Map a window's planar voxel footprint to an image-pixel crop box.

    Image horizontal axis ↔ voxel planar_axes[0]; vertical ↔ planar_axes[1].
    With ``flip_y`` (world y up while image rows go down) the voxel axis is
    reversed so the map's top matches the rendered ``top`` preview.
    """
    size = int(win.size)
    sx, sy = world_voxel[planar_axes[0]], world_voxel[planar_axes[1]]
    o0 = int(win.origin[planar_axes[0]])
    o1 = int(win.origin[planar_axes[1]])

    u0 = o0 / sx
    u1 = (o0 + size) / sx
    if flip_y:
        v0 = (sy - (o1 + size)) / sy  # voxel +axis points up → image top
        v1 = (sy - o1) / sy
    else:
        v0 = o1 / sy
        v1 = (o1 + size) / sy
    return (u0 * img_w, v0 * img_h, u1 * img_w, v1 * img_h)


def encode_window_topo_conds(
    pipeline: Any,
    windows: Sequence[Any],
    world_voxel: tuple[int, int, int],
    topology_cfg: dict,
    out_dir: str,
    *,
    planar_axes: tuple[int, int] = (0, 1),
    flip_y: bool = True,
) -> list:
    """(torch imported lazily inside.)"""
    """Encode one visual conditioning token set per window.

    Returns a list aligned with ``windows`` of float tensors ``[P, 768]`` (CLIP
    patch tokens after ``visual_projection``, CLS dropped), on the pipeline device.
    """
    import torch
    from transformers import CLIPImageProcessor, CLIPModel

    image_path = topology_cfg["image"]
    if not os.path.isabs(image_path):
        for base in (os.getcwd(), os.path.dirname(out_dir)):
            cand = os.path.join(base, image_path)
            if os.path.isfile(cand):
                image_path = cand
                break
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"topology map not found: {topology_cfg['image']}")

    cache_dir = os.path.join(out_dir, "cache", "topo_conds")
    os.makedirs(cache_dir, exist_ok=True)
    sig = _topo_signature(image_path)
    sig.update(
        {
            "clip": CLIP_LOCAL_DIR,
            "flip_y": bool(flip_y),
            "planar_axes": list(planar_axes),
            "world_voxel": list(world_voxel),
            "drop_cls": True,
        }
    )
    meta_path = os.path.join(cache_dir, "meta.json")
    use_cache = False
    if os.path.isfile(meta_path):
        try:
            with open(meta_path) as f:
                old = json.load(f)
            use_cache = all(old.get(k) == v for k, v in sig.items())
        except (OSError, json.JSONDecodeError):
            use_cache = False

    # Window index → grid position, to lay out the debug contact sheet.
    grid_ix = [int(w.grid_index[0]) for w in windows]
    grid_iy = [int(w.grid_index[1]) for w in windows]
    gw, gh = max(grid_ix) + 1, max(grid_iy) + 1
    tile_px = 128
    sheet = Image.new("RGB", (gw * tile_px, gh * tile_px), (255, 255, 255))

    conds: list = [None] * len(windows)

    if use_cache:
        for wi, win in enumerate(windows):
            conds[wi] = torch.load(os.path.join(cache_dir, f"win_{wi}.pt"), map_location=pipeline.device)
        # Rebuild the contact sheet from cached crops if present.
        sheet_path = os.path.join(out_dir, "debug", "topo_crops.png")
        if os.path.isfile(sheet_path):
            sheet = Image.open(sheet_path).convert("RGB")
        print(f"[topo] loaded {len(windows)} cached window conds ← {cache_dir}")
    else:
        print(f"[topo] loading shared CLIP vision tower from {CLIP_LOCAL_DIR} (zero-train visual_projection)")
        clip = CLIPModel.from_pretrained(CLIP_LOCAL_DIR)
        clip.eval().to(pipeline.device)
        processor = CLIPImageProcessor.from_pretrained(CLIP_LOCAL_DIR)

        topo_img = Image.open(image_path).convert("RGB")
        iw, ih = topo_img.size
        with torch.no_grad():
            for wi, win in enumerate(windows):
                box = _window_crop_box(win, world_voxel, planar_axes, iw, ih, flip_y)
                crop = topo_img.crop(tuple(int(round(v)) for v in box))
                sheet.paste(crop.resize((tile_px, tile_px), Image.BICUBIC),
                            (grid_ix[wi] * tile_px, grid_iy[wi] * tile_px))

                pixel = processor(images=crop, return_tensors="pt")["pixel_values"].to(pipeline.device)
                vision_out = clip.vision_model(pixel)
                seq = vision_out.last_hidden_state[:, 1:, :]          # drop CLS → [1,256,1024]
                seq = clip.visual_projection(seq)                    # [1,256,768] joint space
                seq = seq[0].float().to(pipeline.device)             # [256,768]
                conds[wi] = seq
                torch.save(seq.detach().cpu(), os.path.join(cache_dir, f"win_{wi}.pt"))

        with open(meta_path, "w") as f:
            json.dump(sig, f, indent=2)
        del clip
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[topo] encoded {len(windows)} window conds (each {tuple(conds[0].shape)}) → {cache_dir}")

    os.makedirs(os.path.join(out_dir, "debug"), exist_ok=True)
    sheet_path = os.path.join(out_dir, "debug", "topo_crops.png")
    sheet.save(sheet_path)
    print(f"[topo] per-window crop contact sheet → {sheet_path}")
    return conds
