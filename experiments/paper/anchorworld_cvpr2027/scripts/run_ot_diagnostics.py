#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

EXP = Path(__file__).resolve().parents[1]
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
sys.path.insert(0, str(SOURCE))
from core.anchorworld.anchor_weights import anchor_gaussian_weights
from core.anchorworld.window_morph import build_window_plan
from core.ot_cond_fusion import _pairwise_sq_dists, free_support_w2_barycenter

OUT = EXP / "experiments/ot_diagnostics"
MAX_ITER = 50
TOL = 1e-6


def encode_cases(cases: dict) -> tuple[dict, dict]:
    from transformers import CLIPTextModel, CLIPTokenizerFast

    model_dir = "/root/gpufree-data/models/clip-vit-large-patch14"
    tokenizer = CLIPTokenizerFast.from_pretrained(model_dir)
    model = CLIPTextModel.from_pretrained(model_dir).cuda().eval()
    conds, masks = {}, {}
    with torch.no_grad():
        for case, spec in cases.items():
            prompts = [a["prompt"] for a in spec["anchors"]]
            encoded = tokenizer(prompts, max_length=77, padding="max_length", truncation=True, return_tensors="pt")
            conds[case] = model(input_ids=encoded["input_ids"].cuda()).last_hidden_state.float().cpu().numpy()
            masks[case] = encoded["attention_mask"].numpy().astype(bool)
    return conds, masks


def assignment(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rows, cols = linear_sum_assignment(_pairwise_sq_dists(a, b))
    perm = np.empty(len(rows), dtype=np.int64)
    perm[rows] = cols
    return perm


def solve(supports: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, dict]:
    k_count, t_count, _ = supports.shape
    z = np.einsum("k,ktd->td", weights, supports).astype(np.float64)
    if k_count == 2:
        perm = assignment(supports[0], supports[1])
        matched = supports[1, perm]
        initial_objective = float(sum(
            weights[k] * np.square(z - supports[k, assignment(z, supports[k])]).sum() / t_count
            for k in range(2)
        ))
        z = weights[0] * supports[0] + weights[1] * matched
        final_objective = float(sum(
            weights[k] * np.square(z - (supports[0] if k == 0 else matched)).sum() / t_count
            for k in range(2)
        ))
        return z.astype(np.float32), {
            "iterations": 1, "converged": True,
            "trace": [
                {"iteration": 0, "objective": initial_objective},
                {"iteration": 1, "objective": final_objective},
            ],
            "assignments": [np.arange(t_count), perm],
        }
    trace = []
    final_perms = None
    for iteration in range(MAX_ITER + 1):
        perms = []
        rhs = np.zeros_like(z)
        objective = 0.0
        for k in range(k_count):
            if weights[k] <= 1e-12:
                perms.append(np.arange(t_count))
                continue
            perm = assignment(z, supports[k])
            perms.append(perm)
            matched = supports[k, perm]
            rhs += weights[k] * matched
            objective += weights[k] * float(np.square(z - matched).sum() / t_count)
        trace.append({"iteration": iteration, "objective": objective})
        if iteration == MAX_ITER:
            final_perms = perms
            break
        move = float(np.linalg.norm(rhs - z) / max(np.linalg.norm(z), 1e-12))
        z = rhs
        trace[-1]["relative_move_to_next"] = move
        if move < TOL:
            final_perms = perms
            break
    return z.astype(np.float32), {
        "iterations": len(trace) - 1,
        "converged": bool(trace[-1].get("relative_move_to_next", move) < TOL),
        "trace": trace,
        "assignments": final_perms,
    }


def permutation_distance(a: np.ndarray, b: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> float:
    support_a_to_b = assignment(a, b)
    return float(np.mean(pb[support_a_to_b] != pa))


def closed_form_check(supports: np.ndarray, weights: list[float]) -> dict:
    t0 = time.perf_counter()
    generic = free_support_w2_barycenter(
        supports, weights, max_iter=MAX_ITER, method="hungarian", tol=TOL
    ).astype(np.float64)
    generic_s = time.perf_counter() - t0
    perm = assignment(supports[0], supports[1])
    closed = weights[0] * supports[0] + weights[1] * supports[1, perm]
    align = assignment(closed, generic)
    error = float(np.linalg.norm(generic[align] - closed) / max(np.linalg.norm(closed), 1e-12))
    return {"weights": weights, "relative_frobenius_error": error, "generic_time_s": generic_s}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((EXP / "experiments/cases.json").read_text())
    conds, masks = encode_cases(cases)
    world, windows = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    voxel_to_world = 1.0 / 64.0
    window_rows = []
    closed_rows = []
    all_traces = {}
    summaries = {}

    for case_index, (case, spec) in enumerate(cases.items()):
        anchors = spec["anchors"]
        positions = [
            ((a["position"][0] * 32.0 + 31.5) * voxel_to_world,
             (a["position"][1] * 32.0 + 31.5) * voxel_to_world)
            for a in anchors
        ]
        weights = np.stack([anchor_gaussian_weights(
            [w.center[0] * voxel_to_world, w.center[1] * voxel_to_world],
            positions, sigma=80.0 * voxel_to_world,
        ) for w in windows])
        full = conds[case]
        common = np.logical_and.reduce(masks[case], axis=0)
        content = full[:, common, :]
        z_full, z_content = [], []
        full_perms, content_perms = [], []
        case_traces = {}
        for wi, w in enumerate(windows):
            t0 = time.perf_counter()
            zf, report = solve(full, weights[wi])
            elapsed = time.perf_counter() - t0
            t1 = time.perf_counter()
            zc, report_c = solve(content, weights[wi])
            elapsed_c = time.perf_counter() - t1
            z_full.append(zf)
            z_content.append(zc)
            full_perms.append(report["assignments"])
            content_perms.append(report_c["assignments"])
            linear = np.einsum("k,ktd->td", weights[wi], full)
            linear_c = np.einsum("k,ktd->td", weights[wi], content)
            nonidentity = [float(np.mean(p != np.arange(len(p)))) for p in report["assignments"]]
            nonidentity_c = [float(np.mean(p != np.arange(len(p)))) for p in report_c["assignments"]]
            row = {
                "case_id": case, "anchor_count": len(anchors), "window": wi,
                "grid_x": w.grid_index[0], "grid_y": w.grid_index[1],
                "nonidentity": float(np.mean(nonidentity)),
                "delta_z": float(np.linalg.norm(zf - linear) / max(np.linalg.norm(linear), 1e-12)),
                "iterations": report["iterations"], "converged": report["converged"],
                "ot_time_s": elapsed, "objective_initial": report["trace"][0]["objective"],
                "objective_final": report["trace"][-1]["objective"],
                "content_nonidentity": float(np.mean(nonidentity_c)),
                "content_delta_z": float(np.linalg.norm(zc - linear_c) / max(np.linalg.norm(linear_c), 1e-12)),
                "content_iterations": report_c["iterations"], "content_ot_time_s": elapsed_c,
                "common_content_tokens": int(common.sum()),
            }
            window_rows.append(row)
            case_traces[str(wi)] = {"full": report["trace"], "content": report_c["trace"]}
        z_full = np.stack(z_full)
        z_content = np.stack(z_content)
        neighbor_changes = []
        content_neighbor_changes = []
        for a in range(len(windows)):
            for b in range(a + 1, len(windows)):
                if sum(abs(x - y) for x, y in zip(windows[a].grid_index, windows[b].grid_index)) != 1:
                    continue
                for k in range(len(anchors)):
                    if weights[a, k] <= 1e-12 or weights[b, k] <= 1e-12:
                        continue
                    neighbor_changes.append(permutation_distance(z_full[a], z_full[b], full_perms[a][k], full_perms[b][k]))
                    content_neighbor_changes.append(permutation_distance(z_content[a], z_content[b], content_perms[a][k], content_perms[b][k]))
        for row in window_rows:
            if row["case_id"] == case:
                row["neighbor_assignment_change_mean"] = float(np.mean(neighbor_changes))
                row["content_neighbor_assignment_change_mean"] = float(np.mean(content_neighbor_changes))
        summaries[case] = {
            "padding_fraction": float(1.0 - masks[case].mean()),
            "content_tokens_per_anchor": masks[case].sum(axis=1).tolist(),
            "common_content_tokens": int(common.sum()),
            "nonidentity_mean": float(np.mean([r["nonidentity"] for r in window_rows if r["case_id"] == case])),
            "delta_z_mean": float(np.mean([r["delta_z"] for r in window_rows if r["case_id"] == case])),
            "neighbor_assignment_change_mean": float(np.mean(neighbor_changes)),
            "iterations_mean": float(np.mean([r["iterations"] for r in window_rows if r["case_id"] == case])),
            "ot_time_s_sum": float(sum(r["ot_time_s"] for r in window_rows if r["case_id"] == case)),
        }
        all_traces[case] = case_traces
        if len(anchors) == 2:
            for w in ([0.25, 0.75], [0.5, 0.5], [0.75, 0.25]):
                closed_rows.append({"case_id": case, **closed_form_check(full, w)})
        print(f"[{case_index + 1}/{len(cases)}] {case}: {summaries[case]}", flush=True)

    with (OUT / "ot_window_metrics.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(window_rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(window_rows)
    with (OUT / "k2_closed_form.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(closed_rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(closed_rows)
    (OUT / "ot_traces.json").write_text(json.dumps(all_traces, indent=2) + "\n")
    (OUT / "summary.json").write_text(json.dumps({
        "settings": {"method": "hungarian", "strength": 0.0, "max_iter": MAX_ITER, "tol": TOL, "world": world},
        "per_case": summaries,
        "aggregate": {
            "nonidentity_mean": float(np.mean([r["nonidentity"] for r in window_rows])),
            "delta_z_mean": float(np.mean([r["delta_z"] for r in window_rows])),
            "neighbor_assignment_change_mean": float(np.mean([r["neighbor_assignment_change_mean"] for r in window_rows])),
            "iterations_mean": float(np.mean([r["iterations"] for r in window_rows])),
            "ot_time_s_sum": float(sum(r["ot_time_s"] for r in window_rows)),
            "k2_relative_frobenius_max": float(max(r["relative_frobenius_error"] for r in closed_rows)),
        },
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
