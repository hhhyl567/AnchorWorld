#!/usr/bin/env python3
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SMW = Path("/root/gpufree-data/StyleMorphWorld")
sys.path.insert(0, str(SMW / "scripts"))
import render_tile_previews as rtp

CASES = [
    ("river", SMW / "outputs/demo48_river_serpentine_seed42/gaussians_scene_harm.ply"),
    ("road", SMW / "outputs/demo48_road_serpentine_seed42/gaussians_scene_harm.ply"),
    ("wall", SMW / "outputs/demo48_wall_serpentine_seed42/gaussians_scene_harm.ply"),
    ("carpet", SMW / "outputs/demo48_carpet_serpentine_seed42/gaussians_scene_harm.ply"),
    ("flowers", SMW / "outputs/demo48_flowers_serpentine_seed42/gaussians_scene_harm.ply"),
    ("flowers-bright", SMW / "outputs/demo49_flowers_bright_serpentine_seed42/gaussians_scene_harm.ply"),
    ("lava", SMW / "outputs/demo50_lava_serpentine_seed42/gaussians_scene_harm.ply"),
    ("lavender", SMW / "outputs/demo50_lavender_serpentine_seed42/gaussians_scene_harm.ply"),
    ("loop-wall", SMW / "outputs/site_loop_wall_seed42/gaussians_scene_harm.ply"),
    ("loop-road", SMW / "outputs/site_loop_road_seed42/gaussians_scene_harm.ply"),
    ("loop-river", SMW / "outputs/site_loop_river_seed42/gaussians_scene_harm.ply"),
    ("loop-lava", SMW / "outputs/site_loop_lava_seed42/gaussians_scene_harm.ply"),
]
SITE = Path("/root/gpufree-data/AnchorWorld-website/assets/orbits")
WORK = Path("/root/gpufree-data/orbit_frames")

MODE = sys.argv[1] if len(sys.argv) > 1 else "test"
N = 2 if MODE == "test" else 96
RES = 1024
ELEV = 32.0
DIST_SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.45
FOV = 40.0


def orbit(name, ply):
    frames_dir = WORK / MODE / name
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    print("LOAD", name, flush=True)
    y_up = rtp.resolve_world_y_up(str(ply), None)
    gs = rtp.load_ply_gs(str(ply))
    xyz = gs["xyz"].detach().float().cpu().numpy()
    lo = np.percentile(xyz, 0.5, axis=0)
    hi = np.percentile(xyz, 99.5, axis=0)
    center = 0.5 * (lo + hi)
    ext = hi - lo
    size = float(max(ext[0], ext[2]))
    dist = size * DIST_SCALE
    y_sign = 1.0 if y_up else -1.0
    up = np.array([0.0, y_sign, 0.0], dtype=np.float32)
    print("BBOX", name, ext.round(3).tolist(), "y_up", y_up, flush=True)
    for i in range(N):
        azimuth = (math.pi / 4 if MODE == "test" and i == 1 else 2.0 * math.pi * i / N)
        eye = rtp._oblique_eye(center, dist, azimuth, math.radians(ELEV), y_sign)
        cam = rtp.make_camera(eye, center, up, RES, RES, fov_y_deg=FOV)
        with torch.no_grad():
            Image.fromarray(rtp.render_gs(gs, cam)).save(frames_dir / f"{i:03d}.png")
    print("FRAMES", name, N, flush=True)
    del gs
    torch.cuda.empty_cache()
    if MODE in ("test", "full"):
        return
    SITE.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "%03d.png")
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", pattern,
        "-vf", "scale=720:720:flags=lanczos", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "22", "-preset", "slow", "-movflags", "+faststart",
        str(SITE / f"{name}.mp4"),
    ], check=True)
    Image.open(frames_dir / "000.png").resize((720, 720), Image.LANCZOS).save(
        SITE / f"{name}.jpg", quality=88)
    print("WROTE", name, (SITE / f"{name}.mp4").stat().st_size, flush=True)


def main():
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    for name, ply in CASES:
        if only and name not in only:
            continue
        orbit(name, ply)
    print("ALL_ORBITS_DONE", flush=True)


if __name__ == "__main__":
    main()
