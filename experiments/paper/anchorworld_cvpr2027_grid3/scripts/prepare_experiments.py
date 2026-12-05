#!/usr/bin/env python3
from __future__ import annotations

import csv
import itertools
import json
import subprocess
from copy import deepcopy
from pathlib import Path

import _prepare_common as common

EXP = Path(__file__).resolve().parents[1]
SEEDS = (1201, 2302, 3403)
KINDS = ("city", "forest", "fields", "industrial")
POSITIONS = ((0, 0), (2, 0), (0, 2), (2, 2))


def case_specs() -> list[tuple[tuple[str, ...], tuple[tuple[int, int], ...]]]:
    diagonal = ((0, 0), (2, 2))
    specs = [
        (("city", "forest"), diagonal),
        (("city", "fields"), diagonal),
        (("city", "industrial"), diagonal),
        (("forest", "fields"), diagonal),
        (("forest", "industrial"), diagonal),
        (("fields", "industrial"), diagonal),
        (("city", "forest", "fields"), ((0, 0), (2, 0), (0, 2))),
        (("city", "forest", "industrial"), ((0, 0), (2, 0), (2, 2))),
        (("city", "fields", "industrial"), ((0, 0), (0, 2), (2, 2))),
        (("city", "forest", "fields", "industrial"), POSITIONS),
        (("forest", "city", "industrial", "fields"), POSITIONS),
        (("fields", "industrial", "city", "forest"), POSITIONS),
    ]
    return specs


def main() -> None:
    rows = []
    cases = {}
    for case_index, (layout, positions) in enumerate(case_specs(), 1):
        case = f"grid3_case{case_index:02d}"
        count = len(layout)
        anchors = [{"id": kind, "position": list(position), "label": kind, "prompt": common.P[kind]} for kind, position in zip(layout, positions)]
        if count == 4:
            edges = [[layout[0], layout[1]], [layout[0], layout[2]], [layout[1], layout[3]], [layout[2], layout[3]]]
        else:
            edges = [[layout[i], layout[j]] for i in range(count) for j in range(i + 1, count)]
        kinds = set(layout)
        environment = "urban" if kinds <= {"city", "industrial"} else "natural" if kinds <= {"forest", "fields"} else "mixed"
        cases[case] = {"case_id": case, "anchor_count": count, "environment": environment, "layout": list(layout), "anchors": anchors}
        for seed in SEEDS:
            rows.append({
                "case_id": case, "anchor_count": count, "environment": environment, "seed": seed,
                "config": f"configs/aw_exp_{case}_<method>_seed{seed}.json",
                "selection": "evaluation+gallery_predeclared" if seed == SEEDS[0] else "evaluation",
            })
            for method in ("bb", "linear_b", "ob"):
                name = f"aw_exp_{case}_{method}_seed{seed}"
                cfg = deepcopy(common.BASE)
                cfg["name"] = name
                cfg["grid"] = {"w": 3, "h": 3}
                cfg["anchorworld"]["sigma"] = 40.0
                cfg["anchors"] = deepcopy(anchors)
                cfg["evaluation"] = {"transition_edges": edges}
                ss, slat = common.METHODS[method]
                cfg["morphing"].update({"seed": seed, "cond_fusion": ss, "ss_cond_fusion": ss, "slat_cond_fusion": slat})
                cfg["morphing"]["thin_ground"]["anchor_ids"] = []
                if ss != "ot" and slat != "ot":
                    cfg["morphing"].pop("ot_spatial", None)
                (EXP / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    with (EXP / "experiments/main_manifest.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)
    (EXP / "experiments/cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
    metadata = {
        "source": str(common.SOURCE), "seeds": SEEDS, "main_runs": 108,
        "world_grid": [3, 3], "corner_positions": POSITIONS, "sigma": 40.0,
        "anchor_count_distribution": {"2": 6, "3": 3, "4": 3},
        "layout_rule": "Six unique semantic pairs, three unique semantic triples, and three four-anchor spatial layouts; fixed before generation",
        "git_commit": subprocess.check_output(["git", "-C", str(common.SOURCE), "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "-C", str(common.SOURCE), "status", "--short"], text=True),
    }
    (EXP / "experiments/environment.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print("Prepared 6 two-anchor + 3 three-anchor + 3 four-anchor cases × 3 new seeds × 3 methods = 108 configs")


if __name__ == "__main__":
    main()
