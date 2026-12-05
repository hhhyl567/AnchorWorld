#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

EXP = Path(__file__).resolve().parents[1]
GRID3 = EXP.parent / "anchorworld_cvpr2027_grid3"
sys.path.insert(0, str(GRID3 / "scripts"))
from evaluate_runs import TAU, anchor_center, region_camera
from run_generation import PY, SOURCE, cleanup_gaussians, run_command
import render_tile_previews as rtp


def write_matrix(path: Path, matrix: np.ndarray, anchors: list[dict], nearest: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tile_id", "tile_x", "tile_y", "nearest_anchor"] + [a["id"] for a in anchors])
        for y in range(3):
            for x in range(3):
                index = y * 3 + x
                writer.writerow([f"tile_x{x}_y{y}", x, y, anchors[nearest[index]]["id"]] + [float(v) for v in matrix[index]])


def save_heatmaps(ac: np.ndarray, rs: np.ndarray, anchors: list[dict], path: Path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2 + 0.7 * len(anchors), 4.8))
    labels = [a["id"] for a in anchors]
    for ax, matrix, name, vmin, vmax in ((axes[0], ac, "Per-tile AC similarity", -0.05, 0.35), (axes[1], rs, "Per-tile RS", 0.0, 1.0)):
        image = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(labels)), labels=labels, rotation=30, ha="right")
        ax.set_yticks(range(9), labels=[f"({x},{y})" for y in range(3) for x in range(3)])
        ax.set_title(name)
        for index in range(9):
            for column in range(len(labels)):
                ax.text(column, index, f"{matrix[index, column]:.2f}", ha="center", va="center", color="white" if matrix[index, column] < (vmin + vmax) * 0.55 else "black", fontsize=8)
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def evaluate(run: Path, source_run: Path, model, processor) -> dict:
    cfg = json.loads((source_run / "config.json").read_text())
    anchors = cfg["anchors"]
    prompts = [a["prompt"] for a in anchors]
    gs = rtp.load_ply_gs(str(run / "gaussians_scene.ply"))
    images = []
    content = []
    for y in range(3):
        for x in range(3):
            image = rtp.render_gs(gs, region_camera(*anchor_center({"position": [x, y]}),), kernel_size=0.1)
            path = run / f"metrics/tiles/tile_x{x}_y{y}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(path)
            images.append(Image.fromarray(image))
            content.append(float(np.mean(np.any(image < 250, axis=2))))
    with torch.no_grad():
        inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True, truncation=True).to("cuda")
        text = model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
        image = model.get_image_features(pixel_values=inputs["pixel_values"])
        text = text / text.norm(dim=-1, keepdim=True)
        image = image / image.norm(dim=-1, keepdim=True)
        ac = (image @ text.T).float().cpu().numpy()
    rs = np.exp((ac - ac.max(axis=1, keepdims=True)) / TAU)
    rs /= rs.sum(axis=1, keepdims=True)
    positions = np.array([(x, y) for y in range(3) for x in range(3)], dtype=float)
    anchor_positions = np.array([a["position"] for a in anchors], dtype=float)
    distances = np.linalg.norm(positions[:, None, :] - anchor_positions[None, :, :], axis=2)
    nearest = distances.argmin(axis=1).tolist()
    target_ac = np.array([ac[i, nearest[i]] for i in range(9)])
    target_rs = np.array([rs[i, nearest[i]] for i in range(9)])
    neighbors = [(y * 3 + x, y * 3 + x + 1) for y in range(3) for x in range(2)] + [(y * 3 + x, (y + 1) * 3 + x) for y in range(2) for x in range(3)]
    metrics = {
        "run": run.name, "source_run": str(source_run), "case_id": cfg["name"].removeprefix("aw_exp_").split(f"_{cfg['morphing']['ss_cond_fusion']}_seed")[0],
        "seed": int(cfg["morphing"]["seed"]), "method": cfg["morphing"]["ss_cond_fusion"] + "+" + cfg["morphing"]["slat_cond_fusion"],
        "anchor_ids": [a["id"] for a in anchors],
        "tile_order": [f"tile_x{x}_y{y}" for y in range(3) for x in range(3)],
        "nearest_anchor_indices": nearest, "nearest_anchor_rule": "Euclidean distance in grid coordinates; ties use original anchor order",
        "ac_matrix": ac.tolist(), "rs_matrix": rs.tolist(),
        "target_ac_mean": float(target_ac.mean()), "target_rs_mean": float(target_rs.mean()),
        "neighbor_ac_mean_abs_change": float(np.mean([np.abs(ac[i] - ac[j]).mean() for i, j in neighbors])),
        "neighbor_rs_mean_abs_change": float(np.mean([np.abs(rs[i] - rs[j]).mean() for i, j in neighbors])),
        "ac_std_over_tiles_per_anchor": ac.std(axis=0).tolist(),
        "tile_content_fraction": content, "temperature": TAU,
        "camera": "Same fixed top-perspective regional camera centered at each of the 3x3 tile centers",
    }
    case_id = source_run.name.removeprefix("aw_exp_").rsplit("_", 2)[0]
    metrics["case_id"] = case_id
    write_matrix(run / "metrics/tile_ac_matrix.csv", ac, anchors, nearest)
    write_matrix(run / "metrics/tile_rs_matrix.csv", rs, anchors, nearest)
    save_heatmaps(ac, rs, anchors, run / "metrics/tile_ac_rs.png", source_run.name)
    (run / "metrics/tile_semantics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    del gs
    torch.cuda.empty_cache()
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from transformers import CLIPModel, CLIPProcessor
    model_dir = "/root/gpufree-data/models/clip-vit-large-patch14"
    model = CLIPModel.from_pretrained(model_dir).cuda().eval()
    processor = CLIPProcessor.from_pretrained(model_dir)
    manifest = json.loads((EXP / "experiments/tile_eval_manifest.json").read_text())
    status_path = EXP / "experiments/tile_eval_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    completed = 0
    for entry in manifest["runs"]:
        name = entry["name"]
        if args.only and name != args.only:
            continue
        source_run = Path(entry["source_run"])
        run = EXP / "outputs/tile_eval" / name
        if status.get(name, {}).get("status") == "complete" and (run / "metrics/tile_semantics.json").is_file():
            continue
        if run.exists() and any(run.iterdir()) and not (run / "gaussians_scene.ply").is_file():
            raise SystemExit(f"Refusing to mix incomplete output without PLY: {run}")
        run.mkdir(parents=True, exist_ok=True)
        status[name] = {"status": "running", "source_run": str(source_run)}
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        if not (run / "gaussians_scene.ply").is_file():
            morph = json.loads((source_run / "config.json").read_text())["morphing"]
            cmd = [PY, str(SOURCE / "scripts/redecode_from_coords.py"), f"--src={source_run}", f"--out={run}", f"--config={source_run / 'config.json'}", "--reuse_slat", "--decode_mode=logit_blend", "--logit_blend_emit=overlap", f"--overlap_opacity_mode={morph.get('overlap_opacity_mode', 'coverage')}"]
            log = EXP / "logs/tile_eval" / f"{name}_decode.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            rc, elapsed, peak = run_command(cmd, log)
            if rc != 0 or not (run / "gaussians_scene.ply").is_file():
                status[name].update(status="decode_failed", returncode=rc, elapsed_s=elapsed)
                status_path.write_text(json.dumps(status, indent=2) + "\n")
                raise SystemExit(f"Decode failed: {name}; files retained")
        log = EXP / "logs/tile_eval" / f"{name}_eval.log"
        try:
            with log.open("w") as f:
                metrics = evaluate(run, source_run, model, processor)
        except Exception:
            status[name]["status"] = "evaluation_failed"
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            raise
        cleanup = cleanup_gaussians(run)
        status[name].update(status="complete", target_ac_mean=metrics["target_ac_mean"], target_rs_mean=metrics["target_rs_mean"], cleanup=cleanup)
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        completed += 1
        print(f"[tile eval {completed}] {name}: AC={metrics['target_ac_mean']:.4f} RS={metrics['target_rs_mean']:.4f}", flush=True)
        if args.limit and completed >= args.limit:
            break


if __name__ == "__main__":
    main()
