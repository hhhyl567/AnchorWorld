#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
SOURCE_EXP = EXP.parent / "anchorworld_cvpr2027_grid3"
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
MASTER_SEED = 20261113


def main() -> None:
    rng = np.random.default_rng(MASTER_SEED)
    excluded = {2025, 314, 42, 1201, 2302, 3403}
    seeds = []
    while len(seeds) < 9:
        value = int(rng.integers(1000, 10000))
        if value not in excluded and value not in seeds:
            seeds.append(value)
    v3_seeds = seeds[6:9]
    cases = json.loads((SOURCE_EXP / "experiments/cases.json").read_text())
    rows = []
    for seed in v3_seeds:
        for case in cases.values():
            case_id = case["case_id"]
            rows.append({
                "case_id": case_id, "anchor_count": case["anchor_count"],
                "environment": case["environment"], "seed": seed,
                "config": f"configs/aw_exp_{case_id}_<method>_seed{seed}.json",
                "selection": "evaluation+gallery_predeclared" if seed == v3_seeds[0] else "evaluation",
            })
            for method in ("bb", "linear_b", "ob"):
                source_name = f"aw_exp_{case_id}_{method}_seed1201"
                cfg = json.loads((SOURCE_EXP / f"configs/{source_name}.json").read_text())
                name = f"aw_exp_{case_id}_{method}_seed{seed}"
                cfg["name"] = name
                cfg["morphing"]["seed"] = seed
                (EXP / f"configs/{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    with (EXP / "experiments/main_manifest.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)
    (EXP / "experiments/cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
    metadata = {
        "experiment": "v3", "source_experiment": str(SOURCE_EXP), "source": str(SOURCE),
        "master_seed": MASTER_SEED, "seeds": v3_seeds,
        "selection_rule": "Continue the same PCG64 stream used for seed rounds 1 and 2; take unique draws 7–9 in [1000,9999], excluding earlier AnchorWorld seeds; fixed before generation",
        "main_runs": 108,
        "git_commit": subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "-C", str(SOURCE), "status", "--short"], text=True),
    }
    (EXP / "experiments/environment.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(f"Prepared V3 with new seeds {v3_seeds}: 108 configs")


if __name__ == "__main__":
    main()
