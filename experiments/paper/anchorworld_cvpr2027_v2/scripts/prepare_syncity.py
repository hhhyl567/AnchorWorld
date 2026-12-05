#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "experiments/syncity"


def main() -> None:
    cases = json.loads((EXP / "experiments/cases.json").read_text())
    with (EXP / "experiments/main_manifest.tsv").open() as f:
        manifest = list(csv.DictReader(f, delimiter="\t"))
    (OUT / "instructions").mkdir(parents=True, exist_ok=True)
    for row in manifest:
        case, seed = row["case_id"], int(row["seed"])
        anchors = cases[case]["anchors"]
        tiles = []
        assignments = []
        for y in range(5):
            for x in range(5):
                distances = [((x - a["position"][0]) ** 2 + (y - a["position"][1]) ** 2, i) for i, a in enumerate(anchors)]
                _, nearest = min(distances)
                anchor = anchors[nearest]
                tiles.append({"prompt": anchor["prompt"], "x": x, "y": y})
                assignments.append({"x": x, "y": y, "anchor_id": anchor["id"], "tie_break": "lowest anchor order"})
        instructions = {
            "tiles": tiles,
            "prompt": "{tile_prompt}",
        }
        stem = f"{case}_seed{seed}"
        (OUT / "instructions" / f"{stem}.json").write_text(json.dumps(instructions, indent=2, ensure_ascii=False) + "\n")
        (OUT / "instructions" / f"{stem}_conversion.json").write_text(json.dumps({
            "case_id": case, "seed": seed, "rule": "nearest anchor in 5x5 grid Euclidean distance; ties by original anchor order",
            "assignments": assignments, "planned_run_seed": seed,
            "command": f"python run_pipeline.py --instructions <this>.json --prefix <output> --gradio_url=<local_server> --parallel=False --seed={seed}",
        }, indent=2, ensure_ascii=False) + "\n")
    (OUT / "README.md").write_text("""# SynCity 外部对照输入转换

使用本目录 JSON 作为公开 SynCity 实现的逐 tile prompt。每个 tile 选择欧氏距离最近的 AnchorWorld 锚点 prompt；平局按原锚点顺序。该转换不提供 AnchorWorld 的连续权重、token OT 或初始噪声对应，因此不是相同控制接口。

公开实现：`/root/gpufree-data/Code_base/syncity`，commit `212fbfb`。官方 README 要求至少 48GB NVIDIA GPU、Blender 3.6.19 和需要 Hugging Face 授权的 FLUX.1-dev inpainting server。当前机器为 24GB RTX 4090；在官方依赖与模型服务未满足前，不生成或填写 SynCity 数值，也不以 AnchorWorld 内部模块冒充外部结果。
""")


if __name__ == "__main__":
    main()
