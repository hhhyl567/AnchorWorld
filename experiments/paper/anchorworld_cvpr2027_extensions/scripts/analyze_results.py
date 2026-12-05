#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
CONDITIONS = ("full", "no_geo", "no_provenance", "no_feature_protection")
LABELS = {"full": "Full", "no_geo": "No geometric composition", "no_provenance": "No provenance",
          "no_feature_protection": "No feature protection"}


def load(group: str) -> list[dict]:
    runs = sorted((EXP / f"outputs/{group}").glob("*"))
    return [json.loads((run / "metrics/summary.json").read_text()) for run in runs
            if (run / "metrics/summary.json").is_file()]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values))


def paired_ci(rows: list[dict], condition: str, metric) -> dict:
    full = {(r["concept"], r["seed"]): r for r in rows if r["condition"] == "full"}
    other = {(r["concept"], r["seed"]): r for r in rows if r["condition"] == condition}
    keys = sorted(set(full) & set(other))
    differences = np.array([metric(other[k]) - metric(full[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(20261114)
    if len(differences):
        samples = differences[rng.integers(0, len(differences), size=(10000, len(differences)))].mean(axis=1)
        interval = np.percentile(samples, [2.5, 97.5])
    else:
        interval = [float("nan"), float("nan")]
    return {"pair": f"{condition}-full", "n": len(differences),
            "mean_difference": float(differences.mean()) if len(differences) else None,
            "ci95_low": float(interval[0]), "ci95_high": float(interval[1])}


def audits(topo: list[dict], scale: list[dict], topo_expected: int, scale_expected: int) -> dict:
    report = {"topo_expected": topo_expected, "topo_complete": len(topo),
              "scale_expected": scale_expected, "scale_complete": len(scale),
              "matched": [], "failures": [r["run"] for r in topo + scale if r["failure"]]}
    grouped = defaultdict(dict)
    for row in topo:
        if row["run"].startswith("topo_component_"):
            grouped[(row["concept"], row["seed"])][row["condition"]] = row
    for key, methods in sorted(grouped.items()):
        item = {"concept": key[0], "seed": key[1], "conditions": sorted(methods)}
        if all(c in methods for c in ("full", "no_provenance", "no_feature_protection")):
            hashes = {c: methods[c]["occupancy_sha256"] for c in ("full", "no_provenance", "no_feature_protection")}
            item["same_composed_occupancy"] = len(set(hashes.values())) == 1
            item["occupancy_sha256"] = hashes
            for condition in ("no_provenance", "no_feature_protection"):
                run = EXP / "outputs/topo" / methods[condition]["run"]
                reuse = json.loads((run / "cache_reuse.json").read_text())
                item[f"{condition}_cache_source"] = reuse["source_run"]
                item[f"{condition}_cache_files"] = len(reuse["files"])
                item[f"{condition}_cache_hashes_ok"] = all(
                    hashlib.sha256((run / "cache" / f["path"]).read_bytes()).hexdigest() == f["sha256"]
                    for f in reuse["files"])
        else:
            item["same_composed_occupancy"] = False
        item["ok"] = len(methods) == 4 and item.get("same_composed_occupancy", False) and all(
            item.get(f"{c}_cache_hashes_ok", False) for c in ("no_provenance", "no_feature_protection"))
        report["matched"].append(item)
    report["ok"] = (len(topo) == topo_expected and len(scale) == scale_expected
                    and all(x["ok"] for x in report["matched"]) and not report["failures"])
    (EXP / "experiments/audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def topo_tables(rows: list[dict]) -> None:
    components = [r for r in rows if r["run"].startswith("topo_component_")]
    aggregate = []
    for concept in ("road", "river", "wall"):
        for condition in CONDITIONS:
            selected = [r for r in components if r["concept"] == concept and r["condition"] == condition]
            if not selected:
                continue
            row = {"concept": concept, "condition": condition, "n": len(selected)}
            metrics = {
                "AC": lambda r: r["AC"], "RS": lambda r: r["RS"],
                "concept_clip": lambda r: r["concept_clip_full_view"],
                "concept_coverage": lambda r: r.get("concept_continuity", {}).get("coverage_frac"),
                "concept_gaps": lambda r: r.get("concept_continuity", {}).get("n_gaps"),
                "scene_coverage": lambda r: r["continuity"]["coverage_frac"],
                "band_growth_continuity": lambda r: r["continuity"]["band_cont_ratio"],
                "endpoint_coverage": lambda r: r["continuity"]["endpoint_coverage"],
                "time_s": lambda r: r["total_time"],
                "peak_gpu_mb": lambda r: r["peak_gpu_memory_used_mb_sampled"],
                "gaussians": lambda r: r["num_gaussians"],
            }
            for name, getter in metrics.items():
                values = [getter(r) for r in selected if getter(r) is not None]
                row[name], row[f"{name}_std"] = mean_std(values) if values else (None, None)
            aggregate.append(row)
    write_csv(EXP / "paper/topo_component_summary.csv", aggregate)
    ci_rows = []
    for metric_name, getter in (("AC", lambda r: r["AC"]), ("RS", lambda r: r["RS"]),
                                ("time_s", lambda r: r["total_time"])):
        for condition in CONDITIONS[1:]:
            ci_rows.append({"metric": metric_name, **paired_ci(components, condition, getter)})
    write_csv(EXP / "paper/topo_component_paired_ci.csv", ci_rows)
    lines = []
    for row in aggregate:
        if row["concept"] != "road":
            continue
        coverage = "--" if row["concept_coverage"] is None else f"{row['concept_coverage']:.3f}"
        gaps = "--" if row["concept_gaps"] is None else f"{row['concept_gaps']:.1f}"
        lines.append(f"{LABELS[row['condition']]} & {row['AC']:.4f} & {row['RS']:.4f} & "
                     f"{coverage} & {gaps} & {row['time_s']:.1f} \\\\")
    (EXP / "paper/structure_table.tex").write_text(
        "% Road rows shown; all concepts and seeds are in topo_component_summary.csv. Concept coverage is unavailable for no-geo.\n"
        "\\begin{tabular}{lccccr}\n\\toprule\nCondition & AC & RS & Concept coverage & Gaps & Time (s) \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    layouts = []
    for r in rows:
        if not r["run"].startswith("topo_layout_"):
            continue
        scene = r["continuity"]
        c = r["concept_continuity"]
        layouts.append({"run": r["run"], "layout": r["layout"], "concept": r["concept"],
                        "AC": r["AC"], "RS": r["RS"], "concept_clip": r["concept_clip_full_view"],
                        "concept_coverage": c["coverage_frac"], "concept_gaps": c["n_gaps"], "max_gap_px": c["max_gap_px"],
                        "target_components": c["target_components"], "occupied_components": c["occupied_components"],
                        "false_connections": c["false_connection_count"], "fragments": c["fragmentation_count"],
                        "scene_coverage": scene["coverage_frac"], "endpoint_coverage": scene["endpoint_coverage"],
                        "height_relief": r["provenance"].get("concept_height_relief"),
                        "time_s": r["total_time"], "peak_gpu_mb": r["peak_gpu_memory_used_mb_sampled"]})
    write_csv(EXP / "paper/topo_layout_summary.csv", layouts)


def scale_tables(rows: list[dict]) -> None:
    output = []
    for scan in ("fixed_J", "fixed_K"):
        selected_all = [r for r in rows if scan in r["scans"]]
        levels = sorted({(r["J"], r["K"]) for r in selected_all})
        for J, K in levels:
            selected = [r for r in selected_all if r["J"] == J and r["K"] == K]
            row = {"scan": scan, "J": J, "K": K, "n": len(selected)}
            for name, getter in (("AC", lambda r: r["AC"]), ("RS", lambda r: r["RS"]),
                                 ("time_s", lambda r: r["total_time"]),
                                 ("peak_gpu_mb", lambda r: r["peak_gpu_memory_used_mb_sampled"]),
                                 ("occupancy_voxels", lambda r: r["occupancy_voxels"]),
                                 ("gaussians", lambda r: r["num_gaussians"])):
                row[name], row[f"{name}_std"] = mean_std([getter(r) for r in selected])
            output.append(row)
    write_csv(EXP / "paper/scale_summary.csv", output)
    lines = [f"{r['scan']} & {r['J']} & {r['K']} & {r['n']} & {r['AC']:.4f} & {r['RS']:.4f} & "
             f"{r['time_s']:.1f} & {r['peak_gpu_mb']/1024:.2f} & {r['gaussians']/1e6:.2f} \\\\" for r in output]
    (EXP / "paper/scale_table.tex").write_text(
        "\\begin{tabular}{lrrrccrrr}\n\\toprule\nScan & $J$ & $K$ & $n$ & AC & RS & Time (s) & GPU GiB & Gaussians (M) \\\\\n"
        "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def labeled_image(path: Path, label: str, size=(512, 560)) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail((size[0], size[1] - 48))
    canvas = Image.new("RGB", size, "white")
    canvas.paste(image, ((size[0] - image.width) // 2, 48 + (size[1] - 48 - image.height) // 2))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 12), label, fill="black", font=font(19))
    return canvas


def topo_figures(rows: list[dict]) -> None:
    components = [r for r in rows if r["run"].startswith("topo_component_")]
    selected = [r for r in components if r["seed"] == 1201]
    cell = (512, 560)
    canvas = Image.new("RGB", (cell[0] * 4, cell[1] * 3), "white")
    for row_index, concept in enumerate(("road", "river", "wall")):
        for col_index, condition in enumerate(CONDITIONS):
            match = [r for r in selected if r["concept"] == concept and r["condition"] == condition]
            if match:
                path = EXP / "outputs/topo" / match[0]["run"] / "previews/gaussians_scene_top.png"
                canvas.paste(labeled_image(path, f"{concept} | {LABELS[condition]} | seed 1201", cell),
                             (col_index * cell[0], row_index * cell[1]))
    canvas.save(EXP / "paper/topo_component_comparison.png")
    layouts = [r for r in rows if r["run"].startswith("topo_layout_")]
    layouts.sort(key=lambda r: (r["layout"], r["concept"]))
    canvas = Image.new("RGB", (1024, 560 * max(len(layouts), 1)), "white")
    for index, row in enumerate(layouts):
        run = EXP / "outputs/topo" / row["run"]
        cfg = json.loads((run / "config.json").read_text())
        map_image = labeled_image(Path(cfg["filaments"]["image"]), f"Guide | {row['layout']}", cell)
        result = labeled_image(run / "previews/gaussians_scene_top.png",
                               f"{row['concept']} | {row['layout']} | coverage {row['continuity']['coverage_frac']:.3f}", cell)
        canvas.paste(map_image, (0, index * 560)); canvas.paste(result, (512, index * 560))
    if layouts:
        canvas.save(EXP / "paper/topo_layout_gallery.png")


def scale_figure(rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for col, scan in enumerate(("fixed_J", "fixed_K")):
        selected = [r for r in rows if scan in r["scans"]]
        levels = sorted({(r["J"], r["K"]) for r in selected})
        x = [K if scan == "fixed_J" else J for J, K in levels]
        for row_index, (metric, ylabel) in enumerate((("total_time", "Total time (s)"), ("AC", "AC"))):
            means = [np.mean([r[metric] for r in selected if (r["J"], r["K"]) == level]) for level in levels]
            stds = [np.std([r[metric] for r in selected if (r["J"], r["K"]) == level]) for level in levels]
            axes[row_index, col].errorbar(x, means, yerr=stds, marker="o", capsize=4)
            axes[row_index, col].set_xlabel("K (fixed J=9)" if scan == "fixed_J" else "J (fixed K=4)")
            axes[row_index, col].set_ylabel(ylabel)
            axes[row_index, col].set_xticks(x)
            axes[row_index, col].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(EXP / "paper/scale_scan.png", dpi=200)
    fig.savefig(EXP / "paper/scale_scan.pdf")
    plt.close(fig)


def main() -> None:
    topo = load("topo")
    scale = load("scale")
    with (EXP / "experiments/topo_manifest.tsv").open() as f:
        topo_expected = len(list(csv.DictReader(f, delimiter="\t")))
    scale_expected = 18
    topo_tables(topo)
    scale_tables(scale)
    topo_figures(topo)
    if scale:
        scale_figure(scale)
    report = audits(topo, scale, topo_expected, scale_expected)
    print(json.dumps({"topo_complete": len(topo), "scale_complete": len(scale), "audit_ok": report["ok"]}, indent=2))
    if report["ok"]:
        (EXP / "experiments/PIPELINE_COMPLETE").write_text("complete\n")


if __name__ == "__main__":
    main()
