#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SOURCES = [
    EXP.parent / "anchorworld_cvpr2027_grid3",
    EXP.parent / "anchorworld_cvpr2027_grid3_seed_replicates",
]


def main() -> None:
    runs = []
    for source in SOURCES:
        status = json.loads((source / "experiments/main_status.json").read_text())
        for name, item in status.items():
            if item.get("status") != "complete":
                raise SystemExit(f"Incomplete source run: {source}/{name}")
            run = source / "outputs/main" / name
            if not (run / "cache/world_coords.pt").is_file() or not (run / "cache/world_slat.pt").is_file():
                raise SystemExit(f"Missing source cache: {run}")
            runs.append({"name": name, "source_root": str(source), "source_run": str(run)})
    if len(runs) != 324 or len({r["name"] for r in runs}) != 324:
        raise SystemExit(f"Expected 324 unique grid3 runs, found {len(runs)}")
    (EXP / "experiments/tile_eval_manifest.json").write_text(json.dumps({"runs": runs}, indent=2) + "\n")
    print("Prepared per-tile evaluation for 324 runs: 12 cases × 9 seeds × 3 methods")


if __name__ == "__main__":
    main()
