#!/usr/bin/env python3
from __future__ import annotations

import csv
from pathlib import Path

import _prepare_common as base

EXP = Path(__file__).resolve().parents[1]
base.EXP = EXP
base.CASE_SPECS = [
    ("v2_case01_city_oldtown", 2, "urban", [("city", (0, 0)), ("oldtown", (4, 4))]),
    ("v2_case02_city_jungle", 2, "mixed", [("city", (0, 0)), ("jungle", (4, 4))]),
    ("v2_case03_industrial_forest", 2, "mixed", [("industrial", (0, 0)), ("forest", (4, 4))]),
    ("v2_case04_village_rock", 2, "mixed", [("village", (0, 0)), ("rock", (4, 4))]),
    ("v2_case05_canyon_jungle", 2, "natural", [("canyon", (0, 0)), ("jungle", (4, 4))]),
    ("v2_case06_fields_swamp", 2, "natural", [("fields", (0, 0)), ("swamp", (4, 4))]),
    ("v2_case07_city_oldtown_forest", 3, "mixed", [("city", (0, 0)), ("oldtown", (0, 4)), ("forest", (4, 4))]),
    ("v2_case08_industrial_jungle_swamp", 3, "mixed", [("industrial", (0, 0)), ("jungle", (0, 4)), ("swamp", (4, 4))]),
    ("v2_case09_rock_canyon_forest", 3, "natural", [("rock", (0, 0)), ("canyon", (0, 4)), ("forest", (4, 4))]),
    ("v2_case10_city_oldtown_industrial_jungle", 4, "mixed", [("city", (0, 0)), ("oldtown", (4, 0)), ("industrial", (0, 4)), ("jungle", (4, 4))]),
    ("v2_case11_village_fields_forest_swamp", 4, "mixed", [("village", (0, 0)), ("fields", (4, 0)), ("forest", (0, 4)), ("swamp", (4, 4))]),
    ("v2_case12_rock_canyon_jungle_forest", 4, "natural", [("rock", (0, 0)), ("canyon", (4, 0)), ("jungle", (0, 4)), ("forest", (4, 4))]),
]


def main() -> None:
    base.main()
    gallery = {(case, 2025) for case, *_ in base.CASE_SPECS}
    gallery |= {(case, 314) for case, *_ in base.CASE_SPECS[:4]}
    path = EXP / "experiments/main_manifest.tsv"
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for row in rows:
        key = (row["case_id"], int(row["seed"]))
        row["selection"] = "evaluation+gallery_predeclared" if key in gallery else "evaluation"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print("V2 anchor set confirmed by user; generation must wait for V1 PIPELINE_COMPLETE")


if __name__ == "__main__":
    main()
