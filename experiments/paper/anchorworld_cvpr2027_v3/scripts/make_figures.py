#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
SEED = 2202
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def image(case: str, method: str) -> Image.Image:
    path = EXP / f"outputs/main/aw_exp_{case}_{method}_seed{SEED}/previews/gaussians_scene_oblique.png"
    if not path.is_file():
        raise SystemExit(f"Missing figure image: {path}")
    return Image.open(path).convert("RGB")


def main() -> None:
    with (EXP / "experiments/main_manifest.tsv").open() as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if int(r["seed"]) == SEED]
    rows.sort(key=lambda r: r["case_id"])
    if len(rows) != 12:
        raise SystemExit(f"Expected 12 gallery rows, found {len(rows)}")
    cases = json.loads((EXP / "experiments/cases.json").read_text())
    thumb, label_h = 512, 50
    gallery = Image.new("RGB", (thumb * 4, (thumb + label_h) * 3), "white")
    draw = ImageDraw.Draw(gallery)
    font = ImageFont.truetype(FONT, 22)
    for index, row in enumerate(rows):
        x, y = (index % 4) * thumb, (index // 4) * (thumb + label_h)
        draw.text((x + 10, y + 10), f"{row['case_id']}  |  OB  |  seed {SEED}", fill="black", font=font)
        gallery.paste(image(row["case_id"], "ob").resize((thumb, thumb), Image.Resampling.LANCZOS), (x, y + label_h))
    gallery.save(EXP / "paper/grid3_gallery_12.png")
    gallery.save(EXP / "paper/grid3_gallery_12.pdf", resolution=300)

    selected = ("grid3_case01", "grid3_case04", "grid3_case07", "grid3_case10")
    methods = (("bb", "BB"), ("linear_b", "Linear–B"), ("ob", "OB"))
    label_w, header_h, gap = 400, 90, 14
    comparison = Image.new("RGB", (label_w + thumb * 3 + gap * 2, header_h + thumb * 4 + gap * 3), "white")
    draw = ImageDraw.Draw(comparison)
    header_font = ImageFont.truetype(FONT, 34)
    label_font = ImageFont.truetype(FONT, 21)
    for col, (_, label) in enumerate(methods):
        x = label_w + col * (thumb + gap) + thumb // 2
        draw.text((x, 42), label, fill="black", font=header_font, anchor="mm")
    records = []
    for row, case in enumerate(selected):
        anchors = cases[case]["anchors"]
        by_position = {tuple(a["position"]): a["id"] for a in anchors}
        y = header_h + row * (thumb + gap)
        label = (
            f"{case}  |  K={len(anchors)}\n"
            f"TL {by_position.get((0, 0), '—')}  |  TR {by_position.get((2, 0), '—')}\n"
            f"BL {by_position.get((0, 2), '—')}  |  BR {by_position.get((2, 2), '—')}\nseed {SEED}"
        )
        draw.multiline_text((label_w // 2, y + thumb // 2), label, fill="black", font=label_font, anchor="mm", align="center", spacing=16)
        for col, (method, _) in enumerate(methods):
            x = label_w + col * (thumb + gap)
            comparison.paste(image(case, method).resize((thumb, thumb), Image.Resampling.LANCZOS), (x, y))
            records.append({"case_id": case, "seed": SEED, "method": method})
    comparison.save(EXP / "paper/grid3_method_comparison.png")
    comparison.save(EXP / "paper/grid3_method_comparison.pdf", resolution=300)
    (EXP / "experiments/figure_manifest.json").write_text(json.dumps({
        "gallery": [r["case_id"] for r in rows], "comparison": selected,
        "selection": "All 12 cases for gallery; cases 01, 04, 07, 10 predeclared for method comparison; no quality-based selection",
        "seed": SEED, "images": records,
    }, indent=2) + "\n")
    print("Saved grid3 gallery and three-method comparison")


if __name__ == "__main__":
    main()
