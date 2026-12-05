#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
CASES = [
    ("v2_case02_city_jungle", 2, "City ↔ Jungle"),
    ("v2_case03_industrial_forest", 2, "Industrial ↔ Forest"),
    ("v2_case08_industrial_jungle_swamp", 3, "Industrial + Jungle\n+ Swamp"),
    ("v2_case10_city_oldtown_industrial_jungle", 4, "City + Old Town\n+ Industrial + Jungle"),
]
METHODS = [("bb", "BB"), ("linear_b", "Linear–B"), ("ob", "OB")]
SEED = 2025


def main() -> None:
    with (EXP / "experiments/main_manifest.tsv").open() as f:
        manifest = list(csv.DictReader(f, delimiter="\t"))
    predeclared = {(r["case_id"], int(r["seed"])) for r in manifest if "gallery_predeclared" in r["selection"]}
    records = []
    for case, _, _ in CASES:
        if (case, SEED) not in predeclared:
            raise SystemExit(f"Case was not predeclared for the gallery: {case}")
        audit = json.loads((EXP / f"experiments/audits/{case}_seed{SEED}.json").read_text())
        if not audit["ok"]:
            raise SystemExit(f"Matched audit failed: {case}")
        for method, _ in METHODS:
            run = f"aw_exp_{case}_{method}_seed{SEED}"
            image = EXP / f"outputs/main/{run}/previews/gaussians_scene_oblique.png"
            if not image.is_file():
                raise SystemExit(f"Missing comparison image: {image}")
            records.append({"case_id": case, "seed": SEED, "method": method, "run": run, "image": str(image)})

    thumb = 640
    label_w = 340
    header_h = 100
    gap = 16
    width = label_w + len(METHODS) * thumb + (len(METHODS) - 1) * gap
    height = header_h + len(CASES) * thumb + (len(CASES) - 1) * gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    header_font = ImageFont.truetype(font_path, 38)
    label_font = ImageFont.truetype(font_path, 28)
    meta_font = ImageFont.truetype(font_path, 23)

    for col, (_, label) in enumerate(METHODS):
        x = label_w + col * (thumb + gap) + thumb // 2
        draw.text((x, 44), label, fill="black", font=header_font, anchor="mm")

    for row, (case, count, label) in enumerate(CASES):
        y = header_h + row * (thumb + gap)
        draw.multiline_text(
            (label_w // 2, y + thumb // 2 - 24),
            f"K = {count}\n{label}", fill="black", font=label_font,
            anchor="mm", align="center", spacing=16,
        )
        draw.text(
            (label_w // 2, y + thumb // 2 + 92), f"{case.split('_')[1]}  |  seed {SEED}",
            fill="#444444", font=meta_font, anchor="mm",
        )
        for col, (method, _) in enumerate(METHODS):
            run = f"aw_exp_{case}_{method}_seed{SEED}"
            path = EXP / f"outputs/main/{run}/previews/gaussians_scene_oblique.png"
            image = Image.open(path).convert("RGB").resize((thumb, thumb), Image.Resampling.LANCZOS)
            x = label_w + col * (thumb + gap)
            canvas.paste(image, (x, y))

    png = EXP / "paper/method_comparison.png"
    pdf = EXP / "paper/method_comparison.pdf"
    canvas.save(png)
    canvas.save(pdf, resolution=300)
    (EXP / "paper/method_comparison.tex").write_text(
        "\\includegraphics[width=\\linewidth]{method_comparison.pdf}\n"
    )
    (EXP / "experiments/method_comparison_manifest.json").write_text(json.dumps({
        "selection": "Four predeclared V2 gallery cases covering two, three, and four anchors; no quality-based selection",
        "seed": SEED, "view": "oblique", "columns": [label for _, label in METHODS],
        "rows": [{"case_id": case, "anchor_count": count, "label": label} for case, count, label in CASES],
        "images": records,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {png} and {pdf}; {len(CASES)} cases × {len(METHODS)} matched methods")


if __name__ == "__main__":
    main()
