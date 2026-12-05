#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


def region_camera(x: float, z: float) -> dict:
    return rtp.make_camera(np.array([x, 1.6, z], dtype=np.float32),
                           np.array([x, 0.0, z], dtype=np.float32),
                           np.array([0.0, 0.0, -1.0], dtype=np.float32),
                           RES, RES, fov_y_deg=40.0)


def normalized(features: torch.Tensor) -> torch.Tensor:
    return features / features.norm(dim=-1, keepdim=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    run = args.run.resolve()
    target = run / "metrics/summary.json"
    if target.is_file():
        return
    cfg = json.loads((EXP / "configs" / f"{run.name}.json").read_text())
    anchors = cfg["anchors"]
    gs = rtp.load_ply_gs(str(run / "scene_yup.ply"))
    images = []
    content = []
    for anchor in anchors:
        x = float(anchor["position"][0]) - 1.0
        z = -(float(anchor["position"][1]) - 1.0)
        camera = region_camera(x, z)
        image = rtp.render_gs(gs, camera, kernel_size=0.1)
        path = run / "metrics/anchors" / f"{anchor['id']}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(path)
        images.append(Image.open(path).convert("RGB"))
        content.append(float(np.mean(np.any(image < 250, axis=2))))
    from transformers import CLIPModel, CLIPProcessor
    model_dir = "/root/gpufree-data/models/clip-vit-large-patch14"
    model = CLIPModel.from_pretrained(model_dir).cuda().eval()
    processor = CLIPProcessor.from_pretrained(model_dir)
    prompts = [a["prompt"] for a in anchors]
    with torch.no_grad():
        inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True, truncation=True).to("cuda")
        text = normalized(model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]))
        image = normalized(model.get_image_features(pixel_values=inputs["pixel_values"]))
        similarities = (image @ text.T).float().cpu().numpy()
    softmax = np.exp((similarities - similarities.max(axis=1, keepdims=True)) / TAU)
    softmax /= softmax.sum(axis=1, keepdims=True)
    ac = np.diag(similarities)
    rs = np.diag(softmax)
    status = json.loads((EXP / "experiments/status.json").read_text()).get(run.name, {})
    conversion = json.loads((run / "scene_yup.json").read_text())
    summary = {
        "run": run.name, "case_id": cfg["case_id"], "seed": cfg["seed"], "method": cfg["method"],
        "anchor_count": len(anchors), "AC": float(ac.mean()), "RS": float(rs.mean()),
        "AC_per_anchor": ac.tolist(), "RS_per_anchor": rs.tolist(),
        "similarity_matrix": similarities.tolist(), "content_fraction_per_anchor": content,
        "failure": bool(np.mean(content) < 0.01),
        "failure_rule": "mean anchor-region nonwhite content fraction < 0.01",
        "total_time": status.get("elapsed_s"), "peak_gpu_memory_used_mb_sampled": status.get("peak_gpu_memory_used_mb_sampled"),
        "num_gaussians": conversion["num_gaussians"], "native_ply_sha256": conversion["source_sha256"],
        "clip_model": "openai/clip-vit-large-patch14", "regional_specificity_temperature": TAU,
        "resolution": RES, "world_extent": [3, 3], "coordinate_system": "converted Y-up for unified evaluation",
        "coordinate_transform": conversion["transform"], "coordinate_scale": conversion.get("scale", 1.0),
        "anchor_coordinate_mapping": "x=position[0]-1; z=-(position[1]-1)",
        "camera": {"type": "fixed_top_perspective", "eye_y": 1.6, "target_y": 0.0, "fov_y": 40.0},
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"Evaluated {run.name}: AC={summary['AC']:.5f} RS={summary['RS']:.5f} failure={summary['failure']}", flush=True)


if __name__ == "__main__":
    main()
