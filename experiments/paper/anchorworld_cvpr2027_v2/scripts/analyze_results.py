#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parents[1]
PAPER = EXP / "paper"
PAPER.mkdir(exist_ok=True)
METHOD_NAMES = {
    "blend_center+blend_center": "BB",
    "token_linear+blend_center": "Linear--B",
    "ot+blend_center": "OB",
    "blend_center+ot": "BO",
    "ot+ot": "OO",
}


def bootstrap_ci(values: np.ndarray, seed: int = 20261110, n: int = 10000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return tuple(np.percentile(samples, [2.5, 97.5]))


def analyze_ot() -> None:
    path = EXP / "experiments/ot_diagnostics/ot_window_metrics.tsv"
    if not path.is_file():
        return
    df = pd.read_csv(path, sep="\t")
    per_case = df.groupby(["case_id", "anchor_count"], as_index=False).agg(
        nonidentity=("nonidentity", "mean"), delta_z=("delta_z", "mean"),
        neighbor_change=("neighbor_assignment_change_mean", "mean"),
        iterations=("iterations", "mean"), ot_ms_per_window=("ot_time_s", lambda x: 1000 * x.mean()),
        content_nonidentity=("content_nonidentity", "mean"), content_delta_z=("content_delta_z", "mean"),
        padding_fraction=("common_content_tokens", lambda x: 1.0 - x.iloc[0] / 77.0),
    )
    grouped = per_case.groupby("anchor_count").agg({
        "nonidentity": "mean", "delta_z": "mean", "neighbor_change": "mean",
        "iterations": "mean", "ot_ms_per_window": "mean",
        "content_nonidentity": "mean", "content_delta_z": "mean",
    })
    rows = []
    for k, row in grouped.iterrows():
        rows.append(
            f"{k} & {row.nonidentity:.3f} & {row.delta_z:.3f} & {row.neighbor_change:.3f} & "
            f"{row.iterations:.2f} & {row.ot_ms_per_window:.2f} & {row.content_nonidentity:.3f} & {row.content_delta_z:.3f} \\\\"
        )
    (PAPER / "ot_mechanism.tex").write_text(
        "% Automatically generated from measured offline OT diagnostics.\n"
        "\\begin{tabular}{rccccccc}\n\\toprule\n"
        "$K$ & Non-id. & $\\Delta Z$ & Neighbor & Iter. & OT ms/win & Content non-id. & Content $\\Delta Z$ \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    per_case.to_csv(PAPER / "ot_mechanism_by_case.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8))
    labels = [str(k) for k in grouped.index]
    for ax, key, ylabel in zip(axes, ("nonidentity", "delta_z", "neighbor_change"),
                               ("Non-identity assignment", "Relative $\\Delta Z$", "Aligned neighbor change")):
        ax.bar(labels, grouped[key], color="#4477AA")
        ax.set_xlabel("Anchor count $K$"); ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(PAPER / "ot_diagnostics.pdf", bbox_inches="tight")
    fig.savefig(PAPER / "ot_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_main() -> None:
    path = EXP / "metrics/main_scores.tsv"
    if not path.is_file():
        return
    df = pd.read_csv(path, sep="\t")
    if df.empty:
        return
    df["method_label"] = df["method"].map(METHOD_NAMES)
    order = [m for m in ("BB", "Linear--B", "OB") if m in set(df.method_label)]
    means = df.groupby("method_label").agg(AC=("AC", "mean"), RS=("RS", "mean"),
        failures=("failure", "sum"), n=("AC", "size"), total_time_s=("total_time", "mean")).loc[order]
    lines = []
    for method, row in means.iterrows():
        lines.append(f"{method} & {row.AC:.4f} & {row.RS:.4f} & {row.total_time_s:.1f} & {int(row.failures)}/{int(row.n)} \\\\")
    (PAPER / "main_table.tex").write_text(
        "% Automatically generated from measured main runs; update as runs complete.\n"
        "\\begin{tabular}{lcccc}\n\\toprule\nMethod & AC $\\uparrow$ & RS $\\uparrow$ & Time (s) & Failures \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    paired_lines = []
    for left, right in (("OB", "BB"), ("OB", "Linear--B")):
        if left not in set(df.method_label) or right not in set(df.method_label):
            continue
        for metric in ("AC", "RS"):
            a = df.pivot_table(index=["case_id", "seed"], columns="method_label", values=metric)
            if left not in a or right not in a:
                continue
            diff = (a[left] - a[right]).dropna().to_numpy()
            lo, hi = bootstrap_ci(diff)
            paired_lines.append(f"{left} $-$ {right} & {metric} & {len(diff)} & {diff.mean():.4f} & [{lo:.4f}, {hi:.4f}] \\\\")
    if paired_lines:
        (PAPER / "main_paired_ci.tex").write_text(
            "\\begin{tabular}{llrcc}\n\\toprule\nPair & Metric & $n$ & Mean difference & 95\\% CI \\\\\n"
            "\\midrule\n" + "\n".join(paired_lines) + "\n\\bottomrule\n\\end{tabular}\n"
        )
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for ax, metric in zip(axes, ("AC", "RS")):
        ax.bar(order, means.loc[order, metric], color=["#999999", "#EE8866", "#44AA99"][:len(order)])
        ax.set_ylabel(metric); ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(PAPER / "main_metrics.pdf", bbox_inches="tight")
    fig.savefig(PAPER / "main_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_decoder() -> None:
    path = EXP / "metrics/decoder_scores.tsv"
    if not path.is_file():
        return
    df = pd.read_csv(path, sep="\t")
    if df.empty:
        return
    means = df.groupby("condition").agg(
        boundary=("boundary_rgb_jump", "mean"), detail=("interior_laplacian_energy", "mean"),
        seconds=("decoder_time_s", "mean"), gaussians=("num_gaussians", "mean"), pruned=("pruned", "mean"),
    ).reindex(list("ABCDE"))
    lines = []
    for condition, row in means.iterrows():
        if not np.isfinite(row.boundary):
            continue
        lines.append(f"{condition} & {row.boundary:.4f} & {row.detail:.2f} & {row.seconds:.1f} & {row.gaussians / 1e6:.3f} & {row.pruned / 1e6:.3f} \\\\")
    (PAPER / "decoder_table.tex").write_text(
        "\\begin{tabular}{lccccc}\n\\toprule\nCondition & Boundary jump $\\downarrow$ & Interior detail & Decode s & Gaussians (M) & Pruned (M) \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    paired = []
    for a, b in (("D", "A"), ("C", "B"), ("E", "D")):
        for metric in ("boundary_rgb_jump", "interior_laplacian_energy", "decoder_time_s"):
            wide = df.pivot_table(index=["case_id", "seed"], columns="condition", values=metric)
            if a not in wide or b not in wide:
                continue
            diff = (wide[a] - wide[b]).dropna().to_numpy()
            lo, hi = bootstrap_ci(diff)
            paired.append(f"{a} $-$ {b} & {metric} & {len(diff)} & {diff.mean():.4f} & [{lo:.4f}, {hi:.4f}] \\\\")
    if paired:
        (PAPER / "decoder_paired_ci.tex").write_text(
            "\\begin{tabular}{llrcc}\n\\toprule\nPair & Metric & $n$ & Difference & 95\\% CI \\\\\n"
            "\\midrule\n" + "\n".join(paired) + "\n\\bottomrule\n\\end{tabular}\n"
        )


def analyze_stage() -> None:
    main_path = EXP / "metrics/main_scores.tsv"
    stage_path = EXP / "metrics/stage_scores.tsv"
    if not main_path.is_file() or not stage_path.is_file():
        return
    main = pd.read_csv(main_path, sep="\t")
    stage = pd.read_csv(stage_path, sep="\t")
    main = main[(main.seed == 2025) & main.method.isin(("blend_center+blend_center", "ot+blend_center"))]
    df = pd.concat([main, stage], ignore_index=True)
    df["method_label"] = df.method.map(METHOD_NAMES)
    order = [m for m in ("BB", "OB", "BO", "OO") if m in set(df.method_label)]
    means = df.groupby("method_label").agg(AC=("AC", "mean"), RS=("RS", "mean"),
        failures=("failure", "sum"), n=("AC", "size"), seconds=("total_time", "mean")).reindex(order)
    lines = [f"{m} & {r.AC:.4f} & {r.RS:.4f} & {r.seconds:.1f} & {int(r.failures)}/{int(r.n)} \\\\" for m, r in means.iterrows()]
    (PAPER / "stage_table.tex").write_text(
        "\\begin{tabular}{lcccc}\n\\toprule\nSS/SLAT & AC $\\uparrow$ & RS $\\uparrow$ & Time (s) & Failures \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    lines = []
    for a, b in (("OB", "BB"), ("BO", "BB"), ("OO", "OB")):
        for metric in ("AC", "RS"):
            wide = df.pivot_table(index=["case_id", "seed"], columns="method_label", values=metric)
            if a not in wide or b not in wide:
                continue
            diff = (wide[a] - wide[b]).dropna().to_numpy()
            lo, hi = bootstrap_ci(diff)
            lines.append(f"{a} $-$ {b} & {metric} & {len(diff)} & {diff.mean():.4f} & [{lo:.4f}, {hi:.4f}] \\\\")
    (PAPER / "stage_paired_ci.tex").write_text(
        "\\begin{tabular}{llrcc}\n\\toprule\nPair & Metric & $n$ & Difference & 95\\% CI \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
    )


if __name__ == "__main__":
    analyze_ot()
    analyze_main()
    analyze_stage()
    analyze_decoder()
    print("Paper artifacts updated from available measured results")
