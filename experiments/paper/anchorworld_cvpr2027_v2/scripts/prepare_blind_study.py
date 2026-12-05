#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "experiments/blind_study"


def main() -> None:
    with (EXP / "experiments/main_manifest.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    OUT.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=24)
    for rater in (1, 2, 3):
        rng = random.Random(20261110 + rater)
        response_rows = []
        private_rows = []
        for row in rows:
            for baseline in ("bb", "linear_b"):
                pair_id = f"r{rater}_{row['case_id']}_s{row['seed']}_{baseline}_ob"
                methods = [baseline, "ob"]
                rng.shuffle(methods)
                images = []
                for method in methods:
                    name = f"aw_exp_{row['case_id']}_{method}_seed{row['seed']}"
                    path = EXP / "outputs/main" / name / "previews/gaussians_scene_oblique.png"
                    if not path.is_file():
                        raise SystemExit(f"Missing blind-study image: {path}")
                    images.append(Image.open(path).convert("RGB").resize((640, 640), Image.Resampling.LANCZOS))
                canvas = Image.new("RGB", (1280, 690), "white")
                canvas.paste(images[0], (0, 50)); canvas.paste(images[1], (640, 50))
                draw = ImageDraw.Draw(canvas)
                draw.text((280, 10), "LEFT", fill="black", font=font)
                draw.text((920, 10), "RIGHT", fill="black", font=font)
                image_path = OUT / f"rater_{rater}" / f"{pair_id}.png"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                canvas.save(image_path)
                response_rows.append({
                    "pair_id": pair_id, "image": str(image_path.relative_to(OUT)),
                    "anchor_fidelity": "", "transition_preference": "", "detail_preference": "",
                    "allowed_response": "left|right|tie",
                })
                private_rows.append({"pair_id": pair_id, "left": methods[0], "right": methods[1], "case_id": row["case_id"], "seed": row["seed"]})
        with (OUT / f"rater_{rater}_responses.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(response_rows[0])); writer.writeheader(); writer.writerows(response_rows)
        with (OUT / f"rater_{rater}_mapping_private.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(private_rows[0])); writer.writeheader(); writer.writerows(private_rows)
    (OUT / "RESULTS_PENDING").write_text("No human responses have been collected. Do not report preference values until all three response files are completed.\n")


if __name__ == "__main__":
    main()
