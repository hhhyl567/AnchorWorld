#!/usr/bin/env python
"""Three-column sheet: static no-schedule blend vs conflict-aware velocity blend."""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/root/gpufree-data/StyleMorphWorld")
sys.path.insert(0, str(ROOT))
from scripts.make_bary4_detail_montage import ROIS, font, render_run  # noqa: E402

OUT = ROOT / "outputs" / "bary4_experiment"
RUNS = [
    ("aw_bary4_blend_noschedule_seed2025", "静态逐位置 blend"),
    ("aw_bary4_blend_conflict_seed2025", "冲突加权 全程"),
    ("aw_bary4_blend_conflict_late_seed2025", "冲突加权 后期 t≤0.3"),
]
FOCUS = ("city", "city_desert", "desert")


def _open(run: str, name: str) -> Image.Image:
    path = ROOT / "outputs" / run / "previews" / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return Image.open(path).convert("RGB")


def _fit(img: Image.Image, w: int, h: int) -> Image.Image:
    s = min(w / img.width, h / img.height)
    nw, nh = max(1, int(img.width * s)), max(1, int(img.height * s))
    return img.resize((nw, nh), Image.LANCZOS)


def full_sheet() -> None:
    cell_w, img_h, cap_h = 500, 450, 56
    header_h = 88
    cols = len(RUNS)
    views = (("gaussians_scene_top.png", "俯视"), ("gaussians_scene_oblique.png", "斜视"))
    W = cols * cell_w
    H = header_h + len(views) * (img_h + cap_h)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), "bary4 seed2025 · 冲突感知速度融合", fill="black", font=font(28))
    draw.text((16, 50), "均无 blend_schedule；仍用原始锚点条件", fill=(80, 80, 80), font=font(16))
    for c, (_run, label) in enumerate(RUNS):
        draw.text((c * cell_w + cell_w // 2, header_h - 8), label, fill="black", font=font(20), anchor="ms")
    for r, (fname, vlabel) in enumerate(views):
        y0 = header_h + r * (img_h + cap_h)
        draw.line([0, y0, W, y0], fill=(210, 210, 210), width=1)
        for c, (run, _label) in enumerate(RUNS):
            im = _fit(_open(run, fname), cell_w - 16, img_h - 8)
            x = c * cell_w + (cell_w - im.width) // 2
            y = y0 + cap_h + (img_h - im.height) // 2
            canvas.paste(im, (x, y))
            draw.text((c * cell_w + 12, y0 + 8), vlabel, fill=(60, 60, 60), font=font(18))
    dest = OUT / "comparison_conflict.jpg"
    canvas.save(dest, quality=90)
    print("saved", dest, canvas.size)


def detail_sheet(view: str) -> None:
    cell = 440
    cap_h = 28
    row_w = 150
    header_h = 78
    rows = [r for r in ROIS if r[0] in FOCUS]
    cols = len(RUNS)
    W = row_w + cols * cell
    H = header_h + len(rows) * (cell + cap_h)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    title = "俯视近景" if view == "top" else "斜视近景"
    draw.text((16, 14), f"冲突感知 · {title}", fill="black", font=font(26))
    for c, (_run, label) in enumerate(RUNS):
        draw.text((row_w + c * cell + cell // 2, header_h - 6), label, fill="black", font=font(16), anchor="ms")
    for r, (key, label, *_box) in enumerate(rows):
        y0 = header_h + r * (cell + cap_h)
        draw.rectangle([0, y0, row_w, y0 + cell + cap_h], fill=(245, 245, 248))
        draw.text((row_w // 2, y0 + (cell + cap_h) // 2), label, fill="black", font=font(18), anchor="mm")
        for c, (run, _label) in enumerate(RUNS):
            path = ROOT / "outputs" / run / "previews_detail" / f"{key}_{view}.png"
            im = Image.open(path).convert("RGB").resize((cell - 8, cell - 8), Image.LANCZOS)
            canvas.paste(im, (row_w + c * cell + 4, y0 + cap_h // 2))
    dest = OUT / f"comparison_conflict_details_{view}.jpg"
    canvas.save(dest, quality=90)
    print("saved", dest, canvas.size)


def main() -> None:
    full_sheet()
    for run, _label in RUNS:
        if not (ROOT / "outputs" / run / "previews_detail" / "city_top.png").is_file():
            render_run(ROOT / "outputs" / run)
    detail_sheet("top")
    detail_sheet("oblique")


if __name__ == "__main__":
    main()
