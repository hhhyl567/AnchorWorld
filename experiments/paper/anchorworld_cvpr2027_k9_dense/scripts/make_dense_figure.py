#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

EXP = Path(__file__).resolve().parents[1]
RUN = EXP / "outputs/main/aw_exp_dense81_random_ob_seed2025"


def main() -> None:
    panels = [
        ("81 random anchors", EXP / "paper/dense81_layout.png"),
        ("Top", RUN / "previews/gaussians_scene_top.png"),
        ("Oblique", RUN / "previews/gaussians_scene_oblique.png"),
        ("Side", RUN / "previews/gaussians_scene_side.png"),
    ]
    size, header, gap = 720, 58, 16
    canvas = Image.new("RGB", (size * 2 + gap, (size + header) * 2 + gap), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
    for index, (label, path) in enumerate(panels):
        if not path.is_file():
            raise SystemExit(f"Missing demo panel: {path}")
        x, y = (index % 2) * (size + gap), (index // 2) * (size + header + gap)
        draw.text((x + size // 2, y + 27), label, fill="black", font=font, anchor="mm")
        source = Image.open(path).convert("RGB")
        fitted = ImageOps.contain(source, (size, size), Image.Resampling.LANCZOS)
        canvas.paste(fitted, (x + (size - fitted.width) // 2, y + header + (size - fitted.height) // 2))
    canvas.save(EXP / "paper/dense81_demo.png")
    canvas.save(EXP / "paper/dense81_demo.pdf", resolution=300)
    print("Saved dense81 demo figure")


if __name__ == "__main__":
    main()
