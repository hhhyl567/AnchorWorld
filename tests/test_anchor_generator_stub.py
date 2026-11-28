"""Tests for the SMW_ANCHOR_STUB fallback branch of core.anchor_generator.

No FLUX / no diffusers weights needed — the stub returns deterministic PIL
images from :func:`_stub_anchor_image`.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from core import anchor_generator


def test_generate_anchor_image_stub_returns_labeled_color(monkeypatch):
    monkeypatch.setenv("SMW_ANCHOR_STUB", "1")
    img = anchor_generator.generate_anchor_image(
        prompt="small town",
        style_label="anime",
        width=128,
        height=128,
        seed=7,
    )
    assert isinstance(img, Image.Image)
    assert img.size == (128, 128)
    assert img.mode == "RGBA", f"stub must return RGBA to skip rembg, got {img.mode}"
    a = np.asarray(img)
    # alpha 有真实变化 (非全 255) → TRELLIS 会跳 rembg
    alpha = a[..., 3]
    assert alpha.max() > 200 and alpha.min() < 50, f"alpha should span most of range, got ({alpha.min()},{alpha.max()})"
    # 只统计 alpha>0 的区域,避免全透明像素稀释色调
    mask = alpha > 32
    rgb = a[..., :3][mask].astype(np.float32) / 255.0
    mean = rgb.mean(axis=0)
    # anime = (1.0, 0.55, 0.75) → pink-dominant, R > G, B > G
    assert mean[0] > mean[1], f"R>G expected for anime pink, got mean={mean}"
    assert mean[2] > mean[1], f"B>G expected for anime pink, got mean={mean}"


def test_generate_anchor_image_stub_electronic_is_cyan_shifted(monkeypatch):
    monkeypatch.setenv("SMW_ANCHOR_STUB", "1")
    img = anchor_generator.generate_anchor_image(
        prompt="city",
        style_label="electronic",
        width=64,
        height=64,
        seed=3,
    )
    a = np.asarray(img)
    mask = a[..., 3] > 32
    rgb = a[..., :3][mask].astype(np.float32) / 255.0
    mean = rgb.mean(axis=0)
    # electronic = (0.15, 0.85, 1.00) → cyan-dominant, B >= G > R
    assert mean[2] > mean[0], f"B>R expected for electronic cyan, got mean={mean}"
    assert mean[1] > mean[0], f"G>R expected for electronic cyan, got mean={mean}"


def test_extract_control_map_stub_is_grayscale(monkeypatch, tmp_path):
    monkeypatch.setenv("SMW_ANCHOR_STUB", "1")
    # Colorful reference
    ref = Image.new("RGB", (64, 64), (200, 100, 50))
    ref_path = tmp_path / "ref.png"
    ref.save(ref_path)
    m = anchor_generator.extract_control_map(str(ref_path))
    a = np.asarray(m)
    assert a.shape == (64, 64, 3)
    # 三通道相等 = 灰度化的 RGB
    assert (a[..., 0] == a[..., 1]).all()
    assert (a[..., 1] == a[..., 2]).all()


def test_stub_is_deterministic_by_seed(monkeypatch):
    monkeypatch.setenv("SMW_ANCHOR_STUB", "1")
    a = anchor_generator.generate_anchor_image(
        prompt="a", style_label="medieval", width=48, height=48, seed=42
    )
    b = anchor_generator.generate_anchor_image(
        prompt="a", style_label="medieval", width=48, height=48, seed=42
    )
    assert np.asarray(a).shape == np.asarray(b).shape
    # 同 seed 同 label 同尺寸 → 完全一致
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_stub_shares_silhouette_across_labels_with_control_ref(monkeypatch, tmp_path):
    """Build18: 共享 control_reference 时,不同 label 的 stub 图**silhouette 应对齐**
    (alpha 高低跟着 depth 走)—— 这是 ControlNet 的核心 invariant,stub 必须
    模拟才不会让 morph tile 看起来完全散架。"""
    monkeypatch.setenv("SMW_ANCHOR_STUB", "1")
    # 一张"depth"参考:中心亮(前景),四周暗(背景)
    yy, xx = np.mgrid[0:96, 0:96]
    cy = cx = 48
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / 48.0
    depth_arr = (np.clip(1.0 - r, 0.0, 1.0) * 255).astype(np.uint8)
    depth_arr_rgb = np.stack([depth_arr] * 3, axis=-1)
    ref_path = tmp_path / "depth.png"
    Image.fromarray(depth_arr_rgb).save(ref_path)

    img_a = anchor_generator.generate_anchor_image(
        prompt="a", style_label="anime", width=96, height=96, seed=1,
        control_reference=str(ref_path),
    )
    img_b = anchor_generator.generate_anchor_image(
        prompt="a", style_label="electronic", width=96, height=96, seed=2,
        control_reference=str(ref_path),
    )
    aa = np.asarray(img_a)
    ab = np.asarray(img_b)
    assert aa.shape == (96, 96, 4) and ab.shape == (96, 96, 4)

    # alpha silhouette (阈值化) 大部分重合 —— IoU > 0.85
    mask_a = aa[..., 3] > 128
    mask_b = ab[..., 3] > 128
    inter = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    iou = inter / max(union, 1)
    assert iou > 0.85, f"silhouettes should align across labels when sharing depth, IoU={iou:.3f}"

    # 但**配色不同** —— 前景区域(mask_a) 的均值 RGB 应可分辨
    fg = mask_a & mask_b
    mean_a = aa[..., :3][fg].astype(np.float32).mean(axis=0) / 255.0
    mean_b = ab[..., :3][fg].astype(np.float32).mean(axis=0) / 255.0
    delta = np.abs(mean_a - mean_b).max()
    assert delta > 0.15, f"colors should differ across labels, max delta={delta:.3f} means={mean_a} vs {mean_b}"


def test_stub_no_control_ref_falls_back_to_radial(monkeypatch):
    """无 control_reference 时保留 Build17 的径向 alpha(向后兼容 3x3_four_corners)."""
    monkeypatch.setenv("SMW_ANCHOR_STUB", "1")
    img = anchor_generator.generate_anchor_image(
        prompt="a", style_label="anime", width=64, height=64, seed=0,
    )
    a = np.asarray(img)
    # 中心 alpha 满,四角 alpha 近 0 —— 径向衰减的特征
    assert a[32, 32, 3] > 200
    assert a[0, 0, 3] < 40
    assert a[63, 63, 3] < 40
