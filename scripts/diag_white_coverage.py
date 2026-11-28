#!/usr/bin/env python3
"""白色像素覆盖率归因：白 = 无高素覆盖（空洞）还是白色表面？

把同一 PLY 用全色（ones）+ 黑底渲染测逐像素 alpha 覆盖，对照正常顶视的白像素：
  - 白色像素 covg≈0 → 真空洞（无几何/弱发射，背景透出）
  - 白色像素 covg≈1 → 白色表面（高斯颜色即白）
并报告水面/植被/土路等参照类别的覆盖率作校准。
另存 _coverage_mask.png（覆盖灰度）与 _white_attribution.png（蓝=有覆盖的白,
红=无覆盖的白）。

用法：
    python scripts/diag_white_coverage.py outputs/<run> [outputs/<run2> ...]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import render_tile_previews as rtp  # noqa: E402
from diff_gaussian_rasterization import (  # noqa: E402
    GaussianRasterizationSettings,
    GaussianRasterizer,
)


def render_coverage(gs, cam, res=2048):
    device = gs["xyz"].device
    H = W = res
    settings = GaussianRasterizationSettings(
        image_height=H, image_width=W,
        tanfovx=math.tan(cam["fov_x_rad"] * 0.5),
        tanfovy=math.tan(cam["fov_y_rad"] * 0.5),
        kernel_size=0.1,
        subpixel_offset=torch.zeros((H, W, 2), device=device),
        bg=torch.zeros(3, device=device), scale_modifier=1.0,
        viewmatrix=cam["world_view_transform"].to(device),
        projmatrix=cam["full_proj_transform"].to(device),
        sh_degree=0, campos=cam["camera_center"].to(device),
        prefiltered=False, debug=False)
    r = GaussianRasterizer(raster_settings=settings)
    n = gs["xyz"].shape[0]
    with torch.no_grad():
        img, _ = r(means3D=gs["xyz"], means2D=torch.zeros_like(gs["xyz"]),
                   shs=None, colors_precomp=torch.ones((n, 3), device=device),
                   opacities=torch.sigmoid(gs["opacity_logit"]).unsqueeze(-1),
                   scales=torch.exp(gs["scales"]),
                   rotations=torch.nn.functional.normalize(gs["rotations"], dim=-1),
                   cov3D_precomp=None)
    return img.clamp(0, 1).mean(0).cpu().numpy()


def analyze(run: str, res: int = 2048) -> None:
    run = Path(run)
    gs = rtp.load_ply_gs(str(run / "gaussians_scene.ply"))
    xyz = gs["xyz"].cpu().numpy()
    cam = rtp.make_views(xyz.min(0), xyz.max(0), res, res, ["top"],
                         world_y_up=True)["top"]
    covg = render_coverage(gs, cam, res=res)
    hi = run / "previews_hi" / "gaussians_scene_top.png"
    if not hi.is_file():
        rtp.render_ply(str(run / "gaussians_scene.ply"), str(run / "previews_hi"),
                       res=res, views="top", world_y_up=True)
    color = np.asarray(Image.open(hi).convert("RGB"), dtype=np.float32) / 255.0
    white = color.min(2) > 0.92
    hole = white & (covg < 0.10)
    envw = white & (covg >= 0.10)
    print(f"\n=== {run} ===")
    print(f"白像素 {int(white.sum()):,}: 无覆盖(空洞) {int(hole.sum()):,} "
          f"({100 * hole.sum() / max(white.sum(), 1):.1f}%) | "
          f"有覆盖(白表面) {int(envw.sum()):,} "
          f"({100 * envw.sum() / max(white.sum(), 1):.1f}%)")
    water = (color[:, :, 2] > 0.45) & (color[:, :, 2] > color[:, :, 0] * 1.2) \
        & (color[:, :, 1] > 0.3)
    green = (color[:, :, 1] > 0.35) & (color[:, :, 1] > color[:, :, 0] * 1.3)
    for name, m in [("水面", water), ("植被", green)]:
        if m.sum():
            print(f"  参照 {name}: covg p50={np.percentile(covg[m], 50):.2f} "
                  f"p10={np.percentile(covg[m], 10):.2f} (n={int(m.sum()):,})")
    vis = color.copy()
    vis[envw] = [0.2, 0.3, 1.0]
    vis[hole] = [1.0, 0.1, 0.1]
    Image.fromarray((vis * 255).astype(np.uint8)).save(run / "_white_attribution.png")
    Image.fromarray((np.clip(covg, 0, 1) * 255).astype(np.uint8)).save(
        run / "_coverage_mask.png")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        analyze(r)
