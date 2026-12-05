#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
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
from topo_continuity import _load_filaments_cfg, _occupancy_image, continuity_for_run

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
    return ((float(anchor["position"][0]) * 32.0 + 31.5) / 64.0,
            -(float(anchor["position"][1]) * 32.0 + 31.5) / 64.0)


def save_render(gs: dict, camera: dict, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = rtp.render_gs(gs, camera, kernel_size=0.1)
    Image.fromarray(image).save(path)
    return float(np.mean(np.any(image < 250, axis=2)))


def normalized(features: torch.Tensor) -> torch.Tensor:
    return features / features.norm(dim=-1, keepdim=True)


def endpoint_metrics(run: Path) -> dict:
    from scipy.ndimage import binary_dilation, convolve
    from skimage.morphology import skeletonize
    from core.topo_field import _resolve_color

    fil = _load_filaments_cfg(run)
    cfg = json.loads((run / "config.json").read_text())
    coords = torch.load(run / "cache/world_coords.pt", map_location="cpu", weights_only=True)
    xyz = coords[:, 1:].numpy().astype(np.float64)
    image = np.asarray(Image.open(fil["image"]).convert("RGB"), dtype=np.float64) / 255.0
    map_h, map_w = image.shape[:2]
    band = np.zeros((map_h, map_w), dtype=bool)
    for cls in fil["classes"]:
        target = _resolve_color(cls.get("color", "black"))
        band |= np.mean(np.abs(image - target[None, None, :]), axis=-1) <= float(fil.get("color_tol", 0.25))
    skeleton = skeletonize(band)
    window_size = int(cfg["anchorworld"].get("window_size", 64))
    voxel_to_world = float(cfg["anchorworld"].get("voxel_to_world", 1.0 / window_size))
    extent_vox = (int(cfg["grid"]["w"]) - 1) * window_size * float(cfg["anchorworld"].get("overlap_ratio", 0.5)) + window_size
    occ = _occupancy_image(xyz, map_w=map_w, map_h=map_h, extent=extent_vox * voxel_to_world,
                           flip_y=bool(fil.get("flip_y", True)), voxel_to_world=voxel_to_world)
    occ_tol = binary_dilation(occ, iterations=3)
    kernel = np.ones((3, 3), dtype=np.int32)
    degree = convolve(skeleton.astype(np.int32), kernel, mode="constant") - 1
    endpoints = skeleton & (degree == 1)
    endpoint_region = binary_dilation(endpoints, iterations=6)
    return {
        "n_endpoints": int(endpoints.sum()),
        "endpoint_coverage": float((endpoint_region & occ_tol).sum() / max(endpoint_region.sum(), 1)) if endpoints.any() else None,
    }


def provenance_path(run: Path) -> tuple[Path | None, str]:
    path = run / "cache/provenance_map.pt"
    if path.is_file():
        return path, "run"
    cfg = json.loads((run / "config.json").read_text())
    source = cfg["experiment"].get("cache_source")
    if source and cfg["experiment"].get("condition") == "no_provenance":
        path = EXP / "outputs/topo" / source / "cache/provenance_map.pt"
        if path.is_file():
            return path, "matched_full_geometry_evaluation_only"
    return None, "unavailable"


def concept_guide_metrics(run: Path) -> dict:
    from scipy.ndimage import binary_dilation, label
    from skimage.morphology import skeletonize
    from core.topo_field import _resolve_color

    path, source = provenance_path(run)
    if path is None:
        return {"available": False}
    cfg = json.loads((run / "config.json").read_text())
    coords = torch.load(run / "cache/world_coords.pt", map_location="cpu", weights_only=True).numpy()
    prov = np.asarray(torch.load(path, map_location="cpu", weights_only=False))
    concept = coords[prov[coords[:, 1], coords[:, 2], coords[:, 3]] >= 0]
    fil = _load_filaments_cfg(run)
    image = np.asarray(Image.open(fil["image"]).convert("RGB"), dtype=np.float64) / 255.0
    map_h, map_w = image.shape[:2]
    band = np.zeros((map_h, map_w), dtype=bool)
    for cls in fil["classes"]:
        target = _resolve_color(cls.get("color", "black"))
        band |= np.mean(np.abs(image - target[None, None, :]), axis=-1) <= float(fil.get("color_tol", 0.25))
    skeleton = skeletonize(band)
    window_size = int(cfg["anchorworld"].get("window_size", 64))
    voxel_to_world = float(cfg["anchorworld"].get("voxel_to_world", 1.0 / window_size))
    extent_vox = (int(cfg["grid"]["w"]) - 1) * window_size * float(cfg["anchorworld"].get("overlap_ratio", 0.5)) + window_size
    occ = _occupancy_image(concept[:, 1:].astype(np.float64), map_w=map_w, map_h=map_h,
                           extent=extent_vox * voxel_to_world, flip_y=bool(fil.get("flip_y", True)),
                           voxel_to_world=voxel_to_world)
    occ_tol = binary_dilation(occ, iterations=3)
    covered = skeleton & occ_tol
    uncovered = skeleton & ~occ_tol
    gap_labels, n_gaps_all = label(uncovered, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(gap_labels.ravel())[1:] if n_gaps_all else np.array([], dtype=np.int64)
    _, target_components = label(band, structure=np.ones((3, 3), dtype=int))
    _, occupied_components = label(band & occ_tol, structure=np.ones((3, 3), dtype=int))
    return {
        "available": True, "provenance_source": source,
        "coverage_frac": float(covered.sum() / max(skeleton.sum(), 1)),
        "n_gaps": int(n_gaps_all), "max_gap_px": int(sizes.max()) if len(sizes) else 0,
        "target_components": int(target_components), "occupied_components": int(occupied_components),
        "false_connection_count": max(0, int(target_components - occupied_components)),
        "fragmentation_count": max(0, int(occupied_components - target_components)),
    }


def provenance_metrics(run: Path) -> dict:
    path, source = provenance_path(run)
    if path is None:
        return {"provenance_available": False}
    from core.topo_persistence import component_gap_distances, occupancy_components

    coords = torch.load(run / "cache/world_coords.pt", map_location="cpu", weights_only=True).numpy()
    prov = np.asarray(torch.load(path, map_location="cpu", weights_only=False))
    pv = prov[coords[:, 1], coords[:, 2], coords[:, 3]]
    concept = coords[pv >= 0]
    oc = occupancy_components(concept)
    gaps = component_gap_distances(concept, oc["comp_id"], oc["sizes"], min_size=32)
    z = concept[:, 3].astype(np.float64) if len(concept) else np.array([])
    return {
        "provenance_available": True, "provenance_source": source,
        "n_concept_voxels": int(len(concept)),
        "n_concept_components": int(oc["n_components"]),
        "largest_concept_component_fraction": float(max(oc["sizes"]) / len(concept)) if len(concept) else 0.0,
        "minimum_large_component_gap": float(gaps[0][0]) if gaps else None,
        "concept_height_p05": float(np.percentile(z, 5)) if len(z) else None,
        "concept_height_p95": float(np.percentile(z, 95)) if len(z) else None,
        "concept_height_relief": float(np.percentile(z, 95) - np.percentile(z, 5)) if len(z) else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    run = args.run.resolve()
    summary_path = run / "metrics/summary.json"
    if summary_path.is_file():
        print(f"Already evaluated: {run.name}")
        return
    if not (run / "gaussians_scene.ply").is_file():
        raise SystemExit(f"Missing Gaussian PLY: {run}")
    from transformers import CLIPModel, CLIPProcessor

    cfg = json.loads((run / "config.json").read_text())
    anchors = cfg["anchors"]
    prompts = [a["prompt"] for a in anchors]
    gs = rtp.load_ply_gs(str(run / "gaussians_scene.ply"))
    images = []
    content = []
    for anchor in anchors:
        x, z = anchor_center(anchor)
        path = run / "metrics/anchors" / f"{anchor['id']}.png"
        content.append(save_render(gs, region_camera(x, z), path))
        images.append(Image.open(path).convert("RGB"))
    model_dir = "/root/gpufree-data/models/clip-vit-large-patch14"
    model = CLIPModel.from_pretrained(model_dir).cuda().eval()
    processor = CLIPProcessor.from_pretrained(model_dir)
    with torch.no_grad():
        inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True, truncation=True).to("cuda")
        text = normalized(model.get_text_features(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]))
        image = normalized(model.get_image_features(pixel_values=inputs["pixel_values"]))
        similarities = (image @ text.T).float().cpu().numpy()
    softmax = np.exp((similarities - similarities.max(axis=1, keepdims=True)) / TAU)
    softmax /= softmax.sum(axis=1, keepdims=True)
    ac = np.diag(similarities)
    rs = np.diag(softmax)
    experiment = cfg["experiment"]
    status = json.loads((EXP / f"experiments/{experiment['group']}_status.json").read_text()).get(run.name, {})
    meta = json.loads((run / "gaussians_scene_meta.json").read_text())
    coords = torch.load(run / "cache/world_coords.pt", map_location="cpu", weights_only=True)
    summary = {
        "run": run.name, **experiment,
        "seed": int(cfg["morphing"]["seed"]), "grid": int(cfg["grid"]["w"]),
        "J": int(cfg["grid"]["w"] * cfg["grid"]["h"]), "K": len(anchors),
        "AC": float(ac.mean()), "RS": float(rs.mean()),
        "AC_per_anchor": ac.tolist(), "RS_per_anchor": rs.tolist(),
        "similarity_matrix": similarities.tolist(), "content_fraction_per_anchor": content,
        "failure": bool(np.mean(content) < 0.01),
        "failure_rule": "mean anchor-region nonwhite content fraction < 0.01",
        "total_time": status.get("elapsed_s"),
        "peak_gpu_memory_used_mb_sampled": status.get("peak_gpu_memory_used_mb_sampled"),
        "num_gaussians": meta.get("num_gaussians"), "num_gaussians_raw": meta.get("num_gaussians_raw"),
        "num_voxels": meta.get("num_voxels"), "occupancy_voxels": int(coords.shape[0]),
        "occupancy_sha256": hashlib.sha256(coords.numpy().tobytes()).hexdigest(),
        "clip_model": "openai/clip-vit-large-patch14", "regional_specificity_temperature": TAU,
        "resolution": RES,
        "camera": {"type": "fixed_top_perspective", "eye_y": CAMERA_Y, "target_y": 0.0, "fov_y": REGION_FOV},
    }
    if experiment["group"] == "topo":
        continuity = continuity_for_run(run)
        continuity.update(endpoint_metrics(run))
        continuity["false_connection_count"] = max(0, -int(continuity["betti_error"]))
        continuity["fragmentation_count"] = max(0, int(continuity["betti_error"]))
        summary["continuity"] = continuity
        summary["concept_continuity"] = concept_guide_metrics(run)
        summary["provenance"] = provenance_metrics(run)
        top_path = run / "previews/gaussians_scene_top.png"
        concept_prompt = cfg["filaments"]["classes"][0]["prompt"]
        with torch.no_grad():
            concept_inputs = processor(text=[concept_prompt], images=[Image.open(top_path).convert("RGB")],
                                       return_tensors="pt", padding=True, truncation=True).to("cuda")
            concept_text = normalized(model.get_text_features(input_ids=concept_inputs["input_ids"],
                                                               attention_mask=concept_inputs["attention_mask"]))
            concept_image = normalized(model.get_image_features(pixel_values=concept_inputs["pixel_values"]))
            summary["concept_clip_full_view"] = float((concept_image @ concept_text.T).item())
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"Evaluated {run.name}: AC={summary['AC']:.5f} RS={summary['RS']:.5f} failure={summary['failure']}", flush=True)


if __name__ == "__main__":
    main()
