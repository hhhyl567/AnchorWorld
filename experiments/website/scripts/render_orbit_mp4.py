#!/usr/bin/env python3
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SMW = Path("/root/gpufree-data/StyleMorphWorld")
sys.path.insert(0, str(SMW / "scripts"))
import render_tile_previews as rtp

CASES = {
    "river": "outputs/demo48_river_serpentine_seed42",
    "road": "outputs/demo48_road_serpentine_seed42",
    "wall": "outputs/demo48_wall_serpentine_seed42",
    "carpet": "outputs/demo48_carpet_serpentine_seed42",
    "lava": "outputs/demo50_lava_serpentine_seed42",
    "loop-wall": "outputs/site_loop_wall_seed42",
    "loop-road": "outputs/site_loop_road_seed42",
    "loop-river": "outputs/site_loop_river_seed42",
    "loop-lava": "outputs/site_loop_lava_seed42",
}
OUT = Path(os.environ.get("OUT_DIR", "/root/gpufree-data/AnchorWorld-website/assets/orbits"))
N, FPS = 192, 24
RES, ELEV, FOV, DIST_SCALE = 1024, 32.0, 40.0, 2.0
CROP, SIZE = (0, 279, 1024, 937), (960, 616)
START = math.pi / 4


def render(name):
    ply = str(SMW / CASES[name] / os.environ.get("PLY_NAME", "gaussians_scene_harm.ply"))
    y_up = rtp.resolve_world_y_up(ply, None)
    gs = rtp.load_ply_gs(ply)
    xyz = gs["xyz"].detach().float().cpu().numpy()
    lo, hi = np.percentile(xyz, 0.5, axis=0), np.percentile(xyz, 99.5, axis=0)
    center = 0.5 * (lo + hi)
    dist = float(max(hi[0] - lo[0], hi[2] - lo[2])) * DIST_SCALE
    y_sign = 1.0 if y_up else -1.0
    up = np.array([0.0, y_sign, 0.0], dtype=np.float32)
    enc = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(OUT / f"{name}.mp4")], stdin=subprocess.PIPE)
    for i in range(N):
        eye = rtp._oblique_eye(center, dist, START + 2.0 * math.pi * i / N, math.radians(ELEV), y_sign)
        cam = rtp.make_camera(eye, center, up, RES, RES, fov_y_deg=FOV)
        with torch.no_grad():
            im = Image.fromarray(rtp.render_gs(gs, cam)).convert("RGB").crop(CROP).resize(SIZE, Image.LANCZOS)
        if i == 0:
            im.save(OUT / f"{name}.jpg", quality=88)
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0
    del gs
    torch.cuda.empty_cache()
    print("MP4", name, (OUT / f"{name}.mp4").stat().st_size, flush=True)


if __name__ == "__main__":
    for n in (sys.argv[1].split(",") if len(sys.argv) > 1 else list(CASES)):
        if "=" in n:
            n, path = n.split("=", 1)
            CASES[n] = path
        render(n)
    print("ALL_MP4_DONE", flush=True)
