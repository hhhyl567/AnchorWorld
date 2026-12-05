#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

EXP = Path(__file__).resolve().parents[1]
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SOURCE / "scripts"))
import render_tile_previews as rtp

RES = 512
TAU = 0.01
CAMERA_Y = 1.6
REGION_FOV = 40.0


def region_camera(x: float, z: float) -> dict:
    return rtp.make_camera(
        np.array([x, CAMERA_Y, z], dtype=np.float32),
        np.array([x, 0.0, z], dtype=np.float32),
        np.array([0.0, 0.0, -1.0], dtype=np.float32),
        RES, RES, fov_y_deg=REGION_FOV,
    )


def anchor_center(anchor: dict) -> tuple[float, float]:
    x = (float(anchor["position"][0]) * 32.0 + 31.5) / 64.0
    z = -(float(anchor["position"][1]) * 32.0 + 31.5) / 64.0
    return x, z


def save_render(gs: dict, camera: dict, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = rtp.render_gs(gs, camera, kernel_size=0.1)
    Image.fromarray(image).save(path)
    nonwhite = float(np.mean(np.any(image < 250, axis=2)))
    return {"content_fraction": nonwhite}


def append_tsv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("main", "stage"), default="main")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    from transformers import CLIPModel, CLIPProcessor

    model_dir = "/root/gpufree-data/models/clip-vit-large-patch14"
    model = CLIPModel.from_pretrained(model_dir).cuda().eval()
    processor = CLIPProcessor.from_pretrained(model_dir)
    runs = sorted((EXP / f"outputs/{args.group}").glob("aw_exp_*"))
    if args.only:
        runs = [run for run in runs if run.name == args.only]
    count = 0
    for run in runs:
        summary_path = run / "metrics/summary.json"
        if summary_path.is_file() or not (run / "gaussians_scene.ply").is_file():
            continue
        cfg = json.loads((run / "config.json").read_text())
        anchors = cfg["anchors"]
        prompts = [a["prompt"] for a in anchors]
        gs = rtp.load_ply_gs(str(run / "gaussians_scene.ply"))
        images = []
        anchor_rows = []
        for anchor in anchors:
            x, z = anchor_center(anchor)
            image_path = run / "metrics/anchors" / f"{anchor['id']}.png"
            render_meta = save_render(gs, region_camera(x, z), image_path)
            images.append(Image.open(image_path).convert("RGB"))
            anchor_rows.append({"anchor": anchor, "render": render_meta})

        with torch.no_grad():
            inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True, truncation=True).to("cuda")
            text = model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
            image = model.get_image_features(pixel_values=inputs["pixel_values"])
            text = text / text.norm(dim=-1, keepdim=True)
            image = image / image.norm(dim=-1, keepdim=True)
            similarities = (image @ text.T).float().cpu().numpy()
        softmax = np.exp((similarities - similarities.max(axis=1, keepdims=True)) / TAU)
        softmax /= softmax.sum(axis=1, keepdims=True)
        ac_values = np.diag(similarities)
        rs_values = np.diag(softmax)
        case = cfg["name"].split("_bb_seed")[0].split("_linear_b_seed")[0].split("_ob_seed")[0].split("_bo_seed")[0].split("_oo_seed")[0].removeprefix("aw_exp_")
        method = cfg["morphing"]["ss_cond_fusion"] + "+" + cfg["morphing"]["slat_cond_fusion"]
        seed = int(cfg["morphing"]["seed"])
        for i, item in enumerate(anchor_rows):
            append_tsv(EXP / f"metrics/{args.group}_anchor_scores.tsv", {
                "case_id": case, "seed": seed, "method": method, "run": run.name,
                "anchor_id": item["anchor"]["id"], "AC": float(ac_values[i]),
                "RS": float(rs_values[i]), "content_fraction": item["render"]["content_fraction"],
                **{f"sim_{anchors[j]['id']}": float(similarities[i, j]) for j in range(len(anchors))},
            })

        transition_rows = []
        transition_config = cfg.get("evaluation", {})
        edge_set = None
        if "transition_edges" in transition_config:
            edge_set = {frozenset(edge) for edge in transition_config["transition_edges"]}
        for i, a in enumerate(anchors):
            for j, b in enumerate(anchors):
                if j <= i:
                    continue
                manhattan = abs(a["position"][0] - b["position"][0]) + abs(a["position"][1] - b["position"][1])
                if edge_set is not None:
                    if frozenset((a["id"], b["id"])) not in edge_set:
                        continue
                elif len(anchors) >= 4 and manhattan != 4:
                    continue
                pair = f"{a['id']}__{b['id']}"
                ax, az = anchor_center(a); bx, bz = anchor_center(b)
                path_images = []
                for step, u in enumerate(np.linspace(0.0, 1.0, 9)):
                    x, z = (1.0 - u) * ax + u * bx, (1.0 - u) * az + u * bz
                    path = run / "metrics/transitions" / pair / f"point_{step}.png"
                    save_render(gs, region_camera(x, z), path)
                    im = Image.open(path).convert("RGB")
                    w, h = im.size
                    crop = im.crop((w // 10, h // 10, w - w // 10, h - h // 10))
                    crop.save(path.with_name(f"point_{step}_crop.png"))
                    path_images.append(crop)
                with torch.no_grad():
                    inputs = processor(images=path_images, return_tensors="pt").to("cuda")
                    feats = model.get_image_features(pixel_values=inputs["pixel_values"])
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                    sims = (feats @ text.T).float().cpu().numpy()
                for step in range(9):
                    row = {"case_id": case, "seed": seed, "method": method, "pair": pair, "position": step / 8.0}
                    row.update({f"sim_{anchors[k]['id']}": float(sims[step, k]) for k in range(len(anchors))})
                    transition_rows.append(row)
        for row in transition_rows:
            append_tsv(EXP / f"metrics/{args.group}_transition_scores.tsv", row)

        total_time = None
        status_path = EXP / f"experiments/{args.group}_status.json"
        if status_path.is_file():
            total_time = json.loads(status_path.read_text()).get(run.name, {}).get("elapsed_s")
        failure = bool(np.mean([r["render"]["content_fraction"] for r in anchor_rows]) < 0.01)
        summary = {
            "case_id": case, "seed": seed, "method": method, "run": run.name,
            "AC": float(ac_values.mean()), "RS": float(rs_values.mean()),
            "AC_per_anchor": ac_values.tolist(), "RS_per_anchor": rs_values.tolist(),
            "similarity_matrix": similarities.tolist(), "failure": failure,
            "failure_rule": "mean anchor-region nonwhite content fraction < 0.01",
            "total_time": total_time, "clip_model": "openai/clip-vit-large-patch14",
            "regional_specificity_temperature": TAU, "resolution": RES,
            "camera": {"type": "fixed_top_perspective", "eye_y": CAMERA_Y, "target_y": 0.0, "fov_y": REGION_FOV},
        }
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        append_tsv(EXP / f"metrics/{args.group}_scores.tsv", {
            "case_id": case, "seed": seed, "method": method, "run": run.name,
            "AC": summary["AC"], "RS": summary["RS"], "failure": failure, "total_time": total_time,
        })
        del gs
        torch.cuda.empty_cache()
        count += 1
        print(f"[evaluated {count}/{len(runs)}] {run.name}: AC={summary['AC']:.5f} RS={summary['RS']:.5f} failure={failure}", flush=True)
        if args.limit and count >= args.limit:
            break


if __name__ == "__main__":
    main()
