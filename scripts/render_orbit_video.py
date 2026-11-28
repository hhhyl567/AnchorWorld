"""
render_orbit_video.py —— 从 3DGS .ply 出一段镜头轨迹 mp4。

Build11 首版只有单一 orbit 圆环。Build12 拆出 `scripts.camera_paths`
（纯 numpy）并让本脚本按 --path 派发到 orbit / dolly_in / dual_ring / arc /
spline。相机 helper 和 DGR 光栅化仍复用 scripts/render_tile_previews.py。

用法：
    # 经典 orbit（保持 Build11 默认，向后兼容）
    python scripts/render_orbit_video.py \\
        --ply outputs/3x3_images/gaussians_scene.ply \\
        --out outputs/3x3_images/orbit.mp4

    # 换镜头语言
    python scripts/render_orbit_video.py \\
        --ply outputs/3x3_images/gaussians_scene.ply \\
        --path dolly_in --out outputs/3x3_images/dolly.mp4

    # 批量：所有场景一次出 orbit + dolly + spline
    python scripts/render_orbit_video.py --batch-dir outputs \\
        --paths orbit,dolly_in,spline

轨迹几何在 `camera_paths.py` 里，几何单测独立于 CUDA。
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from core import _env  # noqa: F401  # sys.path patch for TRELLIS/MorphAny3D

# 复用 render_tile_previews 里已经调对的相机 / 光栅化实现
from scripts.render_tile_previews import (  # type: ignore  # noqa: E402
    load_ply_gs,
    make_camera,
    render_gs,
)
from scripts import camera_paths  # noqa: E402


def _orbit_eye(center: np.ndarray, radius: float, azimuth_rad: float,
               elevation_rad: float) -> np.ndarray:
    """Camera position on an orbit around `center` (thin wrapper kept for
    backward compatibility with tests written against Build11).

    y is up (TRELLIS 约定): elevation raises y, azimuth rotates in x-z plane.
    Prefer `camera_paths.orbit(...)` for new code.
    """
    y = center[1] + radius * math.sin(elevation_rad)
    r_xz = radius * math.cos(elevation_rad)
    x = center[0] + r_xz * math.cos(azimuth_rad)
    z = center[2] + r_xz * math.sin(azimuth_rad)
    return np.array([x, y, z], dtype=np.float32)


def _render_frames(gs: dict, frames: Sequence[camera_paths.Frame],
                   res: int, fov_y_deg: float, kernel_size: float,
                   bg: tuple[float, float, float], writer,
                   progress_every: int = 0) -> None:
    """Rasterize `frames` and push each RGB into `writer`."""
    total = len(frames)
    for i, f in enumerate(frames):
        cam = make_camera(f.eye, f.target, f.up, res, res, fov_y_deg=fov_y_deg)
        img = render_gs(gs, cam, bg=bg, kernel_size=kernel_size)
        writer.append_data(img)
        if progress_every and (i + 1) % progress_every == 0:
            print(f"[cine] frame {i+1}/{total}")


def render_path(ply_path: str,
                out_path: str,
                path: str = "orbit",
                frames: int = 120,
                res: int = 720,
                fps: int = 30,
                fov_y_deg: float = 45.0,
                kernel_size: float = 0.1,
                bg: tuple[float, float, float] = (1.0, 1.0, 1.0),
                path_kwargs: dict | None = None) -> str:
    """Render a video along an arbitrary named camera path. Returns out_path.

    - `path` picks a generator in `scripts.camera_paths.PATHS`
    - `path_kwargs` is forwarded verbatim (extra keys are ignored by make_path).
    """
    # CUDA guard must come BEFORE imageio import — on a CPU-only box without
    # imageio installed, importing it first would raise ModuleNotFoundError
    # and mask the real "no GPU here" story.
    if not torch.cuda.is_available():
        raise RuntimeError("cinematic renderer 需要 CUDA GPU（DGR 是 CUDA 扩展）。")

    import imageio.v2 as imageio  # type: ignore

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)

    t0 = time.time()
    print(f"[cine] path={path}  loading {ply_path} ...")
    gs = load_ply_gs(ply_path)
    xyz = gs["xyz"].cpu().numpy()
    bbox_min = xyz.min(0)
    bbox_max = xyz.max(0)
    center = 0.5 * (bbox_min + bbox_max)
    size = float(np.max(bbox_max - bbox_min))

    cam_frames = camera_paths.make_path(path, center, size, frames, **(path_kwargs or {}))
    print(f"[cine] N={xyz.shape[0]:,}  bbox_size={size:.3f}  frames={len(cam_frames)}  "
          f"{res}×{res}@{fps}fps  out={out_path}")

    writer = imageio.get_writer(out_path, fps=fps, codec="libx264",
                                quality=8, macro_block_size=1)
    try:
        _render_frames(gs, cam_frames, res=res, fov_y_deg=fov_y_deg,
                       kernel_size=kernel_size, bg=bg, writer=writer,
                       progress_every=max(1, len(cam_frames) // 8))
    finally:
        writer.close()

    dt = time.time() - t0
    sz = os.path.getsize(out_path)
    print(f"[cine] wrote {out_path}  ({sz/1e6:.2f} MB, {dt:.1f}s)")
    return out_path


def render_orbit(ply_path: str,
                 out_path: str,
                 frames: int = 120,
                 res: int = 720,
                 fps: int = 30,
                 elevation_deg: float = 20.0,
                 radius_scale: float = 1.8,
                 fov_y_deg: float = 45.0,
                 direction: str = "cw",
                 kernel_size: float = 0.1,
                 bg: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> str:
    """Backwards-compatible orbit shortcut (Build11 signature)."""
    return render_path(
        ply_path=ply_path, out_path=out_path, path="orbit",
        frames=frames, res=res, fps=fps, fov_y_deg=fov_y_deg,
        kernel_size=kernel_size, bg=bg,
        path_kwargs={
            "elevation_deg": elevation_deg,
            "radius_scale": radius_scale,
            "direction": direction,
        },
    )


def batch(root: str,
          pattern: str = "gaussians_scene.ply",
          out_name: str = "orbit.mp4",
          path: str = "orbit",
          paths: Iterable[str] | None = None,
          force: bool = False,
          **kw) -> list[str]:
    """Render one or more camera paths for every match of <root>/**/<pattern>.

    - single path: write to <ply>/<out_name> (skip if exists unless force)
    - `paths`: comma-separated names → write to <ply>/<name>.mp4 each
    - `force=True`: re-render even if target exists (useful after camera preset
      changes, e.g. Build15 elevation bump).
    """
    root_p = Path(root)
    plies = sorted(root_p.rglob(pattern))
    if not plies:
        print(f"[cine] no {pattern!r} under {root}")
        return []

    # normalize paths list
    if isinstance(paths, str):
        path_list = [p.strip() for p in paths.split(",") if p.strip()]
    elif paths:
        path_list = list(paths)
    else:
        path_list = [path]

    print(f"[cine] batch: {len(plies)} scene(s) × {len(path_list)} path(s)")
    out_paths = []
    for ply in plies:
        for pname in path_list:
            # single named path → out_name (Build11 backward compat when path=orbit)
            if len(path_list) == 1:
                out = ply.parent / out_name
            else:
                out = ply.parent / f"{pname}.mp4"
            if out.exists() and not force:
                print(f"[cine] skip existing {out}")
                out_paths.append(str(out))
                continue
            try:
                p = render_path(str(ply), str(out), path=pname, **kw)
                out_paths.append(p)
            except Exception as e:  # noqa: BLE001 - keep batch going
                print(f"[cine] FAILED on {ply} path={pname}: {e!r}")
    return out_paths


def main(ply: str | None = None,
         out: str | None = None,
         path: str = "orbit",
         paths: str | None = None,
         frames: int = 120,
         res: int = 720,
         fps: int = 30,
         elevation_deg: float | None = None,
         radius_scale: float | None = None,
         direction: str | None = None,
         fov_y_deg: float = 45.0,
         kernel_size: float = 0.1,
         top_down: bool = False,
         world_y_up: bool = False,
         batch_dir: str | None = None,
         pattern: str = "gaussians_scene.ply",
         out_name: str = "orbit.mp4",
         force: bool = False) -> None:
    """CLI entry.

    --path (single) or --paths a,b,c (multiple, only in --batch-dir mode)
    orbit-specific knobs (--elevation-deg / --radius-scale / --direction) are
    forwarded via path_kwargs; unknown kwargs are silently ignored by paths
    that don't accept them.

    `--top-down` is a shorthand for `--path top_down` — the elevated orbit
    preset (70°) that renders the scene as a bird's-eye rather than the
    ground-level angle the Build11–13 default produced.

    `--world-y-up`：AnchorWorld ``flip_y`` 场景用；默认 False 兼容旧 ply。

    `--force` re-renders even if the target file already exists (batch mode).
    """
    if top_down:
        if path != "orbit":
            print(f"[cine] warning: --top-down overrides --path={path}")
        path = "top_down"
    path_kwargs = {
        k: v for k, v in {
            "elevation_deg": elevation_deg,
            "radius_scale": radius_scale,
            "direction": direction,
            "world_y_up": True if world_y_up else None,
        }.items() if v is not None
    }
    common = dict(
        frames=frames, res=res, fps=fps, fov_y_deg=fov_y_deg,
        kernel_size=kernel_size, path_kwargs=path_kwargs,
    )
    if batch_dir:
        batch(batch_dir, pattern=pattern, out_name=out_name,
              path=path, paths=paths, force=force, **common)
        return
    if not ply:
        raise ValueError("提供 --ply <path>，或 --batch-dir <dir>")
    if not out:
        out = str(Path(ply).with_name(f"{path}.mp4" if path != "orbit" else out_name))
    render_path(ply, out, path=path, **common)


if __name__ == "__main__":
    import fire
    fire.Fire(main)
