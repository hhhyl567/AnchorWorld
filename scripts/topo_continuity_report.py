"""topo_continuity_report：run 级连续性报告（方向 C，纯测量、无类特化）。

加载 <run>/cache/world_coords.pt 与 provenance_map.pt，对概念体素（prov>0）
输出 H0 占据分量统计与断点距离（分量间最小欧氏距离 + 最近点对位置）。

用法：
    python scripts/topo_continuity_report.py outputs/<run> [--min-size 32]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from core.topo_persistence import (  # noqa: E402
    component_gap_distances,
    occupancy_components,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--min-size", type=int, default=32,
                    help="参与断点配对的最小分量体素数")
    args = ap.parse_args()
    run = args.run

    coords = torch.load(run / "cache/world_coords.pt",
                        map_location="cpu", weights_only=True).numpy()
    prov = torch.load(run / "cache/provenance_map.pt",
                      map_location="cpu", weights_only=False)
    prov = np.asarray(prov)
    # 编码：env = −1，概念类 = 0..K−1（fi 从 0 起）；概念体素 = prov ≥ 0
    pv = prov[coords[:, 1], coords[:, 2], coords[:, 3]]
    concept = coords[pv >= 0]

    oc = occupancy_components(concept)
    gaps = component_gap_distances(
        concept, oc["comp_id"], oc["sizes"], min_size=int(args.min_size))

    report = {
        "run": str(run),
        "n_concept_voxels": int(concept.shape[0]),
        "n_components": oc["n_components"],
        "sizes_desc_top10": oc["sizes_desc"][:10].tolist(),
        "gaps": [
            {"dist": round(g[0], 2),
             "pa": [round(v, 1) for v in g[3]],
             "pb": [round(v, 1) for v in g[4]]}
            for g in gaps[:10]
        ],
    }
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
