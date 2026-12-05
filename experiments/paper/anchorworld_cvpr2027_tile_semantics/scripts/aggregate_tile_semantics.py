#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from run_tile_semantics import save_heatmaps, write_matrix

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    groups = defaultdict(list)
    rows = []
    for path in sorted((EXP / "outputs/tile_eval").glob("aw_exp_*/metrics/tile_semantics.json")):
        item = json.loads(path.read_text())
        groups[(item["case_id"], item["method"])].append(item)
        rows.append({key: item[key] for key in ("run", "case_id", "seed", "method", "target_ac_mean", "target_rs_mean", "neighbor_ac_mean_abs_change", "neighbor_rs_mean_abs_change")})
    if len(rows) != 324:
        raise SystemExit(f"Expected 324 tile evaluations, found {len(rows)}")
    out = EXP / "paper/tile_semantics"
    out.mkdir(parents=True, exist_ok=True)
    for (case, method), items in sorted(groups.items()):
        if len(items) != 9:
            raise SystemExit(f"Expected nine seeds for {case} {method}, found {len(items)}")
        ac = np.mean([np.array(item["ac_matrix"]) for item in items], axis=0)
        rs = np.mean([np.array(item["rs_matrix"]) for item in items], axis=0)
        anchors = [{"id": aid} for aid in items[0]["anchor_ids"]]
        nearest = items[0]["nearest_anchor_indices"]
        stem = f"{case}_{method}"
        write_matrix(out / f"{stem}_ac.csv", ac, anchors, nearest)
        write_matrix(out / f"{stem}_rs.csv", rs, anchors, nearest)
        save_heatmaps(ac, rs, anchors, out / f"{stem}.png", f"{case} | {method} | mean over 9 seeds")
        (out / f"{stem}.json").write_text(json.dumps({
            "case_id": case, "method": method, "n_seeds": 9, "seeds": sorted(item["seed"] for item in items),
            "ac_matrix_mean_over_seeds": ac.tolist(), "rs_matrix_mean_over_seeds": rs.tolist(),
            "tile_order": items[0]["tile_order"], "nearest_anchor_indices": nearest,
        }, indent=2) + "\n")
    df = pd.DataFrame(rows)
    (EXP / "metrics").mkdir(parents=True, exist_ok=True)
    df.to_csv(EXP / "metrics/tile_semantics_scores.tsv", sep="\t", index=False)
    means = df.groupby("method").agg(
        target_AC=("target_ac_mean", "mean"), target_RS=("target_rs_mean", "mean"),
        neighbor_AC_change=("neighbor_ac_mean_abs_change", "mean"),
        neighbor_RS_change=("neighbor_rs_mean_abs_change", "mean"), n=("run", "size"),
    ).reindex(["blend_center+blend_center", "token_linear+blend_center", "ot+blend_center"])
    lines = [f"{method} & {row.target_AC:.4f} & {row.target_RS:.4f} & {row.neighbor_AC_change:.4f} & {row.neighbor_RS_change:.4f} & {int(row.n)} \\\\" for method, row in means.iterrows()]
    (EXP / "paper/tile_semantics_summary.tex").write_text(
        "\\begin{tabular}{lccccr}\n\\toprule\nMethod & Tile AC $\\uparrow$ & Tile RS $\\uparrow$ & Neighbor $\\Delta$AC & Neighbor $\\Delta$RS & $n$ \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    print(f"Aggregated 36 case-method matrices over nine seeds; wrote {len(groups)} heatmap pairs")


if __name__ == "__main__":
    main()
