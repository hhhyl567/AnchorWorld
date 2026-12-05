#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import laplace

EXP = Path(__file__).resolve().parents[1]
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
sys.path.insert(0, str(SOURCE)); sys.path.insert(0, str(SOURCE / "scripts"))
import render_tile_previews as rtp

RES = 640


def render_channels(gs: dict, cam: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    device = gs["xyz"].device
    h, w = RES, RES
    settings = GaussianRasterizationSettings(
        image_height=h, image_width=w,
        tanfovx=float(np.tan(cam["fov_x_rad"] * 0.5)), tanfovy=float(np.tan(cam["fov_y_rad"] * 0.5)),
        kernel_size=0.1, subpixel_offset=torch.zeros((h, w, 2), dtype=torch.float32, device=device),
        bg=torch.zeros(3, dtype=torch.float32, device=device), scale_modifier=1.0,
        viewmatrix=cam["world_view_transform"].to(device), projmatrix=cam["full_proj_transform"].to(device),
        sh_degree=0, campos=cam["camera_center"].to(device), prefiltered=False, debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=settings)
    xyz = gs["xyz"]
    opacity = torch.sigmoid(gs["opacity_logit"]).unsqueeze(-1)
    scales = torch.exp(gs["scales"])
    rotations = torch.nn.functional.normalize(gs["rotations"], dim=-1)
    homogeneous = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=1)
    camera_xyz = homogeneous @ cam["world_view_transform"].to(device)
    depth_values = camera_xyz[:, 2:3].repeat(1, 3)
    common = dict(means3D=xyz, means2D=torch.zeros_like(xyz), shs=None,
                  opacities=opacity, scales=scales, rotations=rotations, cov3D_precomp=None)
    with torch.no_grad():
        alpha, _ = rasterizer(colors_precomp=torch.ones_like(xyz), **common)
        depth, _ = rasterizer(colors_precomp=depth_values, **common)
    alpha = alpha[0].clamp(0, 1).cpu().numpy()
    depth = (depth[0] / torch.maximum(torch.from_numpy(alpha).to(device), torch.full_like(depth[0], 1e-6))).cpu().numpy()
    return alpha, depth


def project_ground(cam: dict, x: float, z: float) -> tuple[float, float]:
    matrix = cam["full_proj_transform"].cpu().numpy()
    clip = np.array([x, 0.0, z, 1.0]) @ matrix
    ndc = clip[:2] / clip[3]
    return float((ndc[0] + 1) * 0.5 * RES), float((1 - ndc[1]) * 0.5 * RES)


def boundary_metrics(rgb: np.ndarray, cam: dict) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    xs = [project_ground(cam, x, 0.0)[0] for x in (0, 0.5, 1.0, 1.5, 2.0)]
    ys = [project_ground(cam, 0.0, z)[1] for z in (0, -0.5, -1.0, -1.5, -2.0)]
    boundary = np.zeros((RES, RES), dtype=bool)
    jumps = []
    for x in xs:
        c = int(round(x))
        if 8 <= c < RES - 8:
            boundary[:, c - 8:c + 9] = True
            jumps.append(np.abs(rgb[:, c + 3].astype(float) - rgb[:, c - 3].astype(float)).mean())
    for y in ys:
        r = int(round(y))
        if 8 <= r < RES - 8:
            boundary[r - 8:r + 9, :] = True
            jumps.append(np.abs(rgb[r + 3].astype(float) - rgb[r - 3].astype(float)).mean())
    interior = ~boundary
    detail = sum(float(np.mean(laplace(rgb[:, :, c].astype(float))[interior] ** 2)) for c in range(3)) / 3.0
    return {
        "boundary_rgb_jump": float(np.mean(jumps)),
        "boundary_canny_avg": float(edges[boundary].mean() / 255.0),
        "interior_canny_avg": float(edges[interior].mean() / 255.0),
        "interior_laplacian_energy": detail,
    }


def append(row: dict) -> None:
    path = EXP / "metrics/decoder_scores.tsv"
    path.parent.mkdir(exist_ok=True)
    exists = path.is_file()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), delimiter="\t")
        if not exists: writer.writeheader()
        writer.writerow(row)


def main() -> None:
    with (EXP / "experiments/decoder_manifest.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    fixed_bbox = np.array([-0.5, -0.5, -2.5]), np.array([2.5, 0.5, 0.5])
    for row in rows:
        name = Path(row["config"]).stem
        run = EXP / "outputs/decoder" / name
        if not (run / "gaussians_scene.ply").is_file():
            continue
        summary_path = run / f"metrics/decoder_{row['condition']}.json"
        if summary_path.is_file():
            continue
        gs = rtp.load_ply_gs(str(run / "gaussians_scene.ply"))
        cameras = rtp.make_views(*fixed_bbox, RES, RES, ["top", "oblique"], world_y_up=True)
        metrics = {"case_id": row["case_id"], "seed": int(row["seed"]), "condition": row["condition"], "run": str(run)}
        for view, cam in cameras.items():
            rgb = rtp.render_gs(gs, cam, kernel_size=0.1)
            alpha, depth = render_channels(gs, cam)
            out = run / f"metrics/decoder_{row['condition']}"
            out.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(out / f"{view}_rgb.png")
            Image.fromarray((alpha * 255).astype(np.uint8)).save(out / f"{view}_opacity.png")
            depth_color = plt.cm.turbo(np.clip(depth / 8.0, 0, 1))[:, :, :3]
            depth_color[alpha < 0.01] = 1.0
            Image.fromarray((depth_color * 255).astype(np.uint8)).save(out / f"{view}_depth.png")
            if view == "top":
                metrics.update(boundary_metrics(rgb, cam))
        meta = json.loads((run / "gaussians_scene_meta.json").read_text())
        status_path = EXP / "experiments/decoder_status.json"
        status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        st = status.get(name, {})
        metrics.update({
            "decoder_time_s": st.get("elapsed_s"), "num_gaussians": meta.get("num_gaussians"),
            "num_gaussians_raw": meta.get("num_gaussians_raw"), "num_gaussians_kept": meta.get("num_gaussians_kept"),
            "pruned": (meta.get("num_gaussians_raw") or meta.get("num_gaussians")) - meta.get("num_gaussians"),
        })
        summary_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
        append(metrics)
        print(f"[decoder eval] {row['case_id']} {row['condition']}: {metrics['boundary_rgb_jump']:.4f}", flush=True)
        del gs
        torch.cuda.empty_cache()
        from run_generation import cleanup_gaussians
        cleanup_gaussians(run)


if __name__ == "__main__":
    main()
