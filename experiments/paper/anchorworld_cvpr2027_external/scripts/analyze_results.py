#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
AW = Path("/root/gpufree-data/AnchorWorldExperiment/anchorworld_cvpr2027_grid3")
METHODS = ("bb", "linear_b", "ob", "map2world_stage1", "trellisworld_reproduction")
LABELS = {
    "bb": "BB", "linear_b": "Linear-B", "ob": "AnchorWorld OB",
    "map2world_stage1": "Map2World (stage 1)",
    "trellisworld_reproduction": "TRELLISWorld (reproduction)",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_rows() -> list[dict]:
    rows = []
    for path in sorted(AW.glob("outputs/main/*/metrics/summary.json")):
        summary = json.loads(path.read_text())
        run = path.parents[1]
        method = next((m for m in ("linear_b", "bb", "ob") if f"_{m}_seed" in run.name), None)
        if method is None:
            continue
        rows.append({
            "case_id": summary["case_id"], "seed": int(summary["seed"]), "method": method,
            "run": run.name, "AC": float(summary["AC"]), "RS": float(summary["RS"]),
            "total_time": summary.get("total_time"), "failure": bool(summary["failure"]),
            "run_dir": str(run), "preview": str(run / "previews/gaussians_scene_top.png"),
        })
    for path in sorted(EXP.glob("outputs/*/metrics/summary.json")):
        summary = json.loads(path.read_text())
        run = path.parents[1]
        rows.append({
            "case_id": summary["case_id"], "seed": int(summary["seed"]), "method": summary["method"],
            "run": run.name, "AC": float(summary["AC"]), "RS": float(summary["RS"]),
            "total_time": summary.get("total_time"), "failure": bool(summary["failure"]),
            "run_dir": str(run), "preview": str(run / "previews/scene_yup_top.png"),
        })
    return rows


def font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def comparison_figure(rows: list[dict], case_id="grid3_case01", seed=1201) -> bool:
    selected = {(r["method"]): r for r in rows
                if r["case_id"] == case_id and r["seed"] == seed and not r["failure"]}
    if any(method not in selected or not Path(selected[method]["preview"]).is_file() for method in METHODS):
        return False
    cell = (512, 560)
    canvas = Image.new("RGB", (cell[0] * len(METHODS), cell[1]), "white")
    for index, method in enumerate(METHODS):
        image = Image.open(selected[method]["preview"]).convert("RGB")
        image.thumbnail((cell[0], cell[1] - 48))
        tile = Image.new("RGB", cell, "white")
        tile.paste(image, ((cell[0] - image.width) // 2, 48))
        draw = ImageDraw.Draw(tile)
        label = LABELS[method]
        draw.text((12, 12), label, fill="black", font=font(22))
        draw.text((12, 532), f"AC {selected[method]['AC']:.3f} | RS {selected[method]['RS']:.3f}",
                  fill="black", font=font(18))
        canvas.paste(tile, (index * cell[0], 0))
    canvas.save(EXP / "paper/external_comparison.png")
    return True


def main() -> None:
    rows = load_rows()
    write_csv(EXP / "paper/external_runs.csv", rows)
    aggregate = []
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        row = {"method": method, "label": LABELS[method], "n": len(selected),
               "failures": sum(r["failure"] for r in selected)}
        for metric in ("AC", "RS", "total_time"):
            values = [r[metric] for r in selected if r[metric] is not None]
            row[metric] = float(np.mean(values)) if values else None
            row[f"{metric}_std"] = float(np.std(values)) if values else None
        aggregate.append(row)
    write_csv(EXP / "paper/external_summary.csv", aggregate)
    lines = []
    for row in aggregate:
        if row["AC"] is None:
            continue
        lines.append(
            f"{row['label']} & {row['n']} & {row['AC']:.4f} $\\pm$ {row['AC_std']:.4f} & "
            f"{row['RS']:.4f} $\\pm$ {row['RS_std']:.4f} & {row['total_time']:.1f} \\\\"
        )
    (EXP / "paper/external_table.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\nMethod & $n$ & AC & RS & Time (s) \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    keys = defaultdict(set)
    for row in rows:
        keys[row["method"]].add((row["case_id"], row["seed"]))
    expected = {(f"grid3_case{index:02d}", seed)
                for index in range(1, 13) for seed in (1201, 2302, 3403)}
    audit = {
        "expected_per_method": len(expected),
        "complete_per_method": {method: len(keys[method]) for method in METHODS},
        "missing_per_method": {method: sorted(list(expected - keys[method])) for method in METHODS},
        "failures": [r["run"] for r in rows if r["failure"]],
        "disclosure": {
            "map2world": "official stage 1 only; DetailEnhancer not used",
            "trellisworld": "independent reproduction, not an official implementation or SynCity result",
            "input_interface": "nearest-anchor tile conversion; no continuous AnchorWorld weights, token OT, or shared noise",
        },
    }
    audit["ok"] = all(keys[method] == expected for method in METHODS) and not audit["failures"]
    (EXP / "experiments/audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    figure = comparison_figure(rows)
    print(json.dumps({"complete": audit["complete_per_method"], "audit_ok": audit["ok"],
                      "comparison_figure": figure}, indent=2))
    if audit["ok"]:
        (EXP / "experiments/PIPELINE_COMPLETE").write_text("complete\n")


if __name__ == "__main__":
    main()
