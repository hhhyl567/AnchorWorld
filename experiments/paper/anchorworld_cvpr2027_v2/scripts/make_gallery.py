#!/usr/bin/env python3
from __future__ import annotations

import csv
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "paper/gallery"


def main() -> None:
    with (EXP / "experiments/main_manifest.tsv").open() as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if "gallery_predeclared" in r["selection"]]
    rows.sort(key=lambda r: (r["case_id"], int(r["seed"])))
    if len(rows) != 16:
        raise SystemExit(f"Expected 16 predeclared gallery cases, got {len(rows)}")
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, row in enumerate(rows, 1):
        name = f"aw_exp_{row['case_id']}_ob_seed{row['seed']}"
        src = EXP / "outputs/main" / name / "previews/gaussians_scene_oblique.png"
        if not src.is_file():
            raise SystemExit(f"Missing predeclared gallery image: {src}")
        dst = OUT / f"case{i:02d}.png"
        shutil.copy2(src, dst)
        cases.append({"index": i, **row, "run": name, "image": str(dst)})
    tex = ["% Predeclared gallery; no quality-based selection."]
    for item in cases:
        anchors = item["case_id"].split("_", 1)[1].replace("_", ", ")
        tex.append(f"\\includegraphics[width=\\linewidth]{{gallery/case{item['index']:02d}.png}} % {item['case_id']}, seed {item['seed']}; anchors: {anchors}")
    (EXP / "paper/world_gallery.tex").write_text("\n".join(tex) + "\n")

    thumb = 512
    label_h = 52
    canvas = Image.new("RGB", (thumb * 4, (thumb + label_h) * 4), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=20)
    for item in cases:
        im = Image.open(item["image"]).convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
        col, row = (item["index"] - 1) % 4, (item["index"] - 1) // 4
        x, y = col * thumb, row * (thumb + label_h)
        canvas.paste(im, (x, y + label_h))
        draw.text((x + 10, y + 8), f"{item['index']:02d}  {item['case_id']}  seed {item['seed']}", fill="black", font=font)
    canvas.save(EXP / "paper/gallery_16.png")
    canvas.save(EXP / "paper/gallery_16.pdf", resolution=300)


if __name__ == "__main__":
    main()
