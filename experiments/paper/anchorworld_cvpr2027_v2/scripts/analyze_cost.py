#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    main_status = json.loads((EXP / "experiments/main_status.json").read_text())
    rows = []
    for method, label in (("bb", "BB"), ("linear_b", "Linear--B"), ("ob", "OB")):
        entries = [v for k, v in main_status.items() if f"_{method}_seed" in k and v.get("status") == "complete"]
        if not entries:
            continue
        rows.append({
            "method": label, "n": len(entries),
            "time_s_mean": float(np.mean([e["elapsed_s"] for e in entries])),
            "time_s_std": float(np.std([e["elapsed_s"] for e in entries])),
            "peak_gpu_mb_sampled_mean": float(np.mean([e["peak_gpu_memory_used_mb_sampled"] for e in entries])),
            "ply_mib_mean": float(np.mean([e["ply_bytes"] / 2**20 for e in entries])),
        })
    (EXP / "paper/cost_summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = [f"{r['method']} & {r['n']} & {r['time_s_mean']:.1f} $\\pm$ {r['time_s_std']:.1f} & {r['peak_gpu_mb_sampled_mean'] / 1024:.2f} & {r['ply_mib_mean']:.1f} \\\\" for r in rows]
    (EXP / "paper/cost_table.tex").write_text(
        "\\begin{tabular}{lrccc}\n\\toprule\nMethod & $n$ & Total time (s) & Sampled GPU peak (GiB) & PLY MiB \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    cost_path = EXP / "experiments/cost_status.json"
    if cost_path.is_file():
        cost = json.loads(cost_path.read_text())
        warm = [v["elapsed_s"] for k, v in cost.items() if k.startswith("ob_cost_warm_") and v.get("status") == "complete"]
        if warm:
            summary = {"cold_s": cost["cold"]["elapsed_s"], "warm_n": len(warm),
                       "warm_mean_s": float(np.mean(warm)), "warm_std_s": float(np.std(warm)),
                       "warm_peak_gpu_mb_sampled": float(np.mean([v["peak_gpu_memory_used_mb_sampled"] for k, v in cost.items() if k.startswith("ob_cost_warm_") and v.get("status") == "complete"]))}
            (EXP / "paper/cold_warm_cost.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
