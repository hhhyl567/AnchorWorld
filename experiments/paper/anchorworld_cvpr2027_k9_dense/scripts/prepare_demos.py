#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from pathlib import Path

import numpy as np

import _prepare_common as common

EXP = Path(__file__).resolve().parents[1]
SEED = 2025
LAYOUT_SEED = 20261112
KINDS = ["city", "oldtown", "industrial", "village", "forest", "rock", "canyon", "jungle", "swamp"]


def config(name: str, anchors: list[dict], method: str, grid: int) -> dict:
    cfg = deepcopy(common.BASE)
    cfg["name"] = name
    cfg["grid"] = {"w": grid, "h": grid}
    cfg["anchors"] = anchors
    ss, slat = common.METHODS[method]
    cfg["morphing"].update({"seed": SEED, "cond_fusion": ss, "ss_cond_fusion": ss, "slat_cond_fusion": slat})
    cfg["morphing"]["thin_ground"]["anchor_ids"] = []
    if ss != "ot" and slat != "ot":
        cfg["morphing"].pop("ot_spatial", None)
    return cfg


def anchor(kind: str, ident: str, position: list[float] | list[int]) -> dict:
    return {"id": ident, "position": position, "label": ident, "prompt": common.P[kind]}


def main() -> None:
    k9_anchors = []
    for iy, row in enumerate((KINDS[:3], KINDS[3:6], KINDS[6:])):
        for ix, kind in enumerate(row):
            k9_anchors.append(anchor(kind, kind, [ix * 2, iy * 2]))
    k9_edges = []
    for iy in range(3):
        for ix in range(3):
            current = k9_anchors[iy * 3 + ix]["id"]
            if ix < 2:
                k9_edges.append([current, k9_anchors[iy * 3 + ix + 1]["id"]])
            if iy < 2:
                k9_edges.append([current, k9_anchors[(iy + 1) * 3 + ix]["id"]])

    entries = []
    for method in ("bb", "linear_b", "ob"):
        name = f"aw_exp_k9_mixed_{method}_seed{SEED}"
        cfg = config(name, k9_anchors, method, 5)
        cfg["evaluation"] = {"transition_edges": k9_edges}
        (EXP / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
        entries.append({"name": name, "group": "k9", "method": method, "config": f"configs/{name}.json"})

    rng = np.random.default_rng(LAYOUT_SEED)
    positions = []
    while len(positions) < 81:
        candidate = rng.uniform(0.25, 8.75, size=2)
        if all(np.linalg.norm(candidate - np.array(p)) >= 0.55 for p in positions):
            positions.append(candidate)
    assigned = [kind for kind in KINDS for _ in range(9)]
    rng.shuffle(assigned)
    dense_anchors = []
    counts = {kind: 0 for kind in KINDS}
    for kind, position in zip(assigned, positions):
        ident = f"{kind}_{counts[kind]:02d}"
        counts[kind] += 1
        dense_anchors.append(anchor(kind, ident, [round(float(position[0]), 6), round(float(position[1]), 6)]))
    name = f"aw_exp_dense81_random_ob_seed{SEED}"
    dense = config(name, dense_anchors, "ob", 9)
    dense["anchorworld"]["sigma"] = 24.0
    dense["evaluation"] = {"transition_edges": []}
    dense["demo"] = {
        "world_grid": [9, 9], "anchor_count": 81, "layout_seed": LAYOUT_SEED,
        "position_sampling": "uniform continuous x/y in [0.25,8.75], minimum pairwise distance 0.55 grid units",
        "semantic_assignment": "nine types, exactly nine anchors per type, shuffled with layout seed",
        "sigma_reason": "Reduced from 80 to 24 for the substantially denser anchor layout; qualitative demo only",
    }
    (EXP / "configs" / f"{name}.json").write_text(json.dumps(dense, indent=2, ensure_ascii=False) + "\n")
    entries.append({"name": name, "group": "dense81", "method": "ob", "config": f"configs/{name}.json"})

    metadata = {
        "source": str(common.SOURCE), "seed": SEED, "layout_seed": LAYOUT_SEED,
        "git_commit": subprocess.check_output(["git", "-C", str(common.SOURCE), "rev-parse", "HEAD"], text=True).strip(),
        "git_status": subprocess.check_output(["git", "-C", str(common.SOURCE), "status", "--short"], text=True),
        "k9": {"world_grid": [5, 5], "anchors": 9, "sigma": 80.0, "methods": ["bb", "linear_b", "ob"]},
        "dense81": dense["demo"],
    }
    (EXP / "experiments/demo_manifest.json").write_text(json.dumps({"runs": entries, "metadata": metadata}, indent=2, ensure_ascii=False) + "\n")
    print("Prepared 3 matched K=9 runs and one 9x9 world with 81 random anchors")


if __name__ == "__main__":
    main()
