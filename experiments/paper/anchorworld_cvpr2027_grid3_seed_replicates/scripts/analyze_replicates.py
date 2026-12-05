#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_results import METHOD_NAMES, bootstrap_ci

EXP = Path(__file__).resolve().parents[1]
PAPER = EXP / "paper"


def analyze_round(name: str, seeds: list[int], df: pd.DataFrame) -> dict:
    current = df[df.seed.isin(seeds)].copy()
    current["method_label"] = current.method.map(METHOD_NAMES)
    order = ["BB", "Linear--B", "OB"]
    means = current.groupby("method_label").agg(
        AC=("AC", "mean"), RS=("RS", "mean"), failures=("failure", "sum"),
        n=("AC", "size"), total_time_s=("total_time", "mean"),
    ).reindex(order)
    lines = [f"{method} & {row.AC:.4f} & {row.RS:.4f} & {row.total_time_s:.1f} & {int(row.failures)}/{int(row.n)} \\\\" for method, row in means.iterrows()]
    (PAPER / f"{name}_table.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\nMethod & AC $\\uparrow$ & RS $\\uparrow$ & Time (s) & Failures \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    paired_lines = []
    summary = {"seeds": seeds, "methods": {}}
    for method, row in means.iterrows():
        summary["methods"][method] = {key: float(row[key]) if key != "n" else int(row[key]) for key in ("AC", "RS", "total_time_s", "n")}
    for left, right in (("OB", "BB"), ("OB", "Linear--B")):
        for metric in ("AC", "RS"):
            wide = current.pivot_table(index=["case_id", "seed"], columns="method_label", values=metric)
            diff = (wide[left] - wide[right]).dropna().to_numpy()
            lo, hi = bootstrap_ci(diff)
            paired_lines.append(f"{left} $-$ {right} & {metric} & {len(diff)} & {diff.mean():.4f} & [{lo:.4f}, {hi:.4f}] \\\\")
            summary[f"{left}_minus_{right}_{metric}"] = {"n": len(diff), "mean": float(diff.mean()), "ci95": [float(lo), float(hi)]}
    (PAPER / f"{name}_paired_ci.tex").write_text(
        "\\begin{tabular}{llrcc}\n\\toprule\nPair & Metric & $n$ & Mean difference & 95\\% CI \\\\\n"
        "\\midrule\n" + "\n".join(paired_lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    return summary


def main() -> None:
    rounds = json.loads((EXP / "experiments/seed_rounds.json").read_text())
    df = pd.read_csv(EXP / "metrics/main_scores.tsv", sep="\t")
    summary = {name: analyze_round(name, seeds, df) for name, seeds in rounds.items()}
    (PAPER / "seed_round_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Updated separate seed-round tables and paired confidence intervals")


if __name__ == "__main__":
    main()
