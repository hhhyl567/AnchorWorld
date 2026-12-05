#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

EXP = Path(__file__).resolve().parents[1]
SOURCE_CASES = Path("/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_grid3/experiments/cases.json")
MAP2WORLD = Path("/root/gpufree-data/3DGS/Map2World/upstream/Map2World")
TRELLISWORLD = Path("/root/gpufree-data/3DGS/TRELLISWORLD")
SEEDS = (1201, 2302, 3403)


def nearest_labels(anchors: list[dict], resolution: int = 192) -> np.ndarray:
    coords = (np.arange(resolution) + 0.5) / resolution * 3.0 - 0.5
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    distances = []
    for anchor in anchors:
        x, y = anchor["position"]
        distances.append((xx - x) ** 2 + (yy - y) ** 2)
    return np.argmin(np.stack(distances), axis=0).astype(np.uint8)


def main() -> None:
    for sub in ("configs", "trellisworld_configs", "assets/segmaps", "experiments", "logs", "metrics", "paper", "outputs"):
        (EXP / sub).mkdir(parents=True, exist_ok=True)
    cases = json.loads(SOURCE_CASES.read_text())
    rows = []
    for case_id, case in cases.items():
        anchors = case["anchors"]
        labels = nearest_labels(anchors)
        prompt_grid = [[[None] for _ in range(3)] for _ in range(3)]
        for x in range(3):
            for y in range(3):
                tile_labels = labels[x * 64:(x + 1) * 64, y * 64:(y + 1) * 64]
                index = int(np.bincount(tile_labels.ravel(), minlength=len(anchors)).argmax())
                prompt_grid[x][y][0] = anchors[index]["prompt"]
        for seed in SEEDS:
            for method in ("map2world_stage1", "trellisworld_reproduction"):
                name = f"ext_{method}_{case_id}_seed{seed}"
                segment_path = EXP / "assets/segmaps" / f"{case_id}.png"
                if not segment_path.is_file():
                    Image.fromarray(labels).save(segment_path)
                config = {
                    "name": name, "case_id": case_id, "seed": seed, "method": method,
                    "chunks": [3, 3, 1], "anchors": anchors,
                    "conversion": {
                        "rule": "nearest anchor in 3x3 planar tile coordinates; ties use original anchor order",
                        "continuous_anchor_weights": False,
                        "segment_map": str(segment_path) if method == "map2world_stage1" else None,
                        "prompt_grid": prompt_grid if method == "trellisworld_reproduction" else None,
                        "coordinate_system": "native right-handed Z-up; converted to Y-up only for unified rendering",
                    },
                    "run": {"scale_level": 2, "no_preset_noise": True} if method == "map2world_stage1" else {
                        "steps": 25, "stride": 8, "cfg_strength": 7.5,
                        "cfg_interval": [0.5, 0.95], "rescale_t": 3.0,
                        "blending": "cosine", "ss_decoder_stride": 16,
                    },
                }
                (EXP / "configs" / f"{name}.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
                if method == "trellisworld_reproduction":
                    tw = {"chunks": [3, 3, 1], "prompt": prompt_grid, "seed": seed, **config["run"]}
                    (EXP / "trellisworld_configs" / f"{name}.json").write_text(json.dumps(tw, indent=2, ensure_ascii=False) + "\n")
                rows.append({"run": name, "case_id": case_id, "seed": seed, "method": method,
                             "anchor_count": len(anchors), "environment": case["environment"],
                             "config": f"configs/{name}.json"})
    with (EXP / "experiments/manifest.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)
    code_files = {
        "map2world": ["stage1_SceneGeneration.py", "stage2_DetailEnhancer.py", "utils.py",
                      "configs/map2world/stage1_SceneGeneration.json", "configs/map2world/stage2_DetailEnhancer.json"],
        "trellisworld": ["trellisworld/cli.py", "trellisworld/pipeline.py", "trellisworld/tiling.py",
                         "trellisworld/backend.py", "trellisworld/render.py"],
    }
    hashes = {}
    for method, files in code_files.items():
        root = MAP2WORLD if method == "map2world" else TRELLISWORLD
        hashes[method] = {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in files}
    environment = {
        "map2world": {"root": str(MAP2WORLD), "commit": "b1880f093142866d35b482d7c0271449eb02982b",
                      "source": "official", "stage": "stage1 only until official DetailEnhancer weights are available"},
        "trellisworld": {"root": str(TRELLISWORLD), "source": "independent reproduction",
                         "paper_metrics_reproduced": False},
        "seeds": SEEDS, "cases": len(cases), "runs_per_method": len(cases) * len(SEEDS),
        "code_sha256": hashes,
        "disclosure": "External methods are not SynCity results and do not share AnchorWorld continuous control or initial noise.",
    }
    (EXP / "experiments/environment.json").write_text(json.dumps(environment, indent=2, ensure_ascii=False) + "\n")
    print(f"Prepared {len(rows)} external runs: {len(cases)} cases x {len(SEEDS)} seeds x 2 methods")


if __name__ == "__main__":
    main()
