"""Opacity and depth companions for one oblique 4096 view."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path[:0] = ["/root/gpufree-data/StyleMorphWorld", "/root/gpufree-data/StyleMorphWorld/scripts"]
import render_tile_previews as R
import torch

ply, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
gs = R.load_ply_gs(ply)
xyz = gs["xyz"].detach().cpu().numpy()
cams = R.make_views(xyz.min(0), xyz.max(0), 4096, 4096, ["oblique"], world_y_up=True)
cam = cams["oblique"]
SH = 0.28209479177387814

def paint(color, bg):
    g = dict(gs)
    g["f_dc"] = (color - 0.5) / SH
    return R.render_gs(g, cam, bg=bg)

white = torch.ones_like(gs["f_dc"])
opacity = paint(white, bg=(0, 0, 0))
Image.fromarray(opacity).save(out / "gaussians_scene_oblique_opacity.png")

center = cam["camera_center"].to(gs["xyz"].device)
dist = torch.linalg.norm(gs["xyz"] - center, dim=-1)
lo, hi = torch.quantile(dist, 0.02), torch.quantile(dist, 0.98)
t = ((dist - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)
# green (near) -> yellow -> orange (far), matching the existing depth plates
near = torch.tensor([0.15, 0.85, 0.25], device=t.device)
far = torch.tensor([0.95, 0.35, 0.05], device=t.device)
rgb = near * (1 - t)[:, None] + far * t[:, None]
depth = paint(rgb, bg=(1, 1, 1))
Image.fromarray(depth).save(out / "gaussians_scene_oblique_depth.png")
print("maps", out, flush=True)
del gs
torch.cuda.empty_cache()
