"""make_posters.py —— 从每个场景的 orbit.mp4 抽首帧当 gallery poster。

- 找 outputs/<scene>/orbit.mp4，写 outputs/<scene>/poster.jpg
- 已存在的 poster 默认跳过（--force 覆盖）
- 走系统 ffmpeg，可用 --ffmpeg 指定路径
- 帧号 --frame（默认 0），场景过暗时可以 --frame 30 取中段

Gallery 里 <video poster="..."> 让静止/播放前也不空白。

用法：
    python scripts/make_posters.py                # 全部 outputs/*/orbit.mp4
    python scripts/make_posters.py --scene 3x3_images
    python scripts/make_posters.py --force        # 覆盖已有 poster.jpg
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class PosterJob:
    scene: str
    video: Path
    poster: Path
    skipped: bool = False
    ok: bool = False
    stderr_tail: str = ""


def _run_ffmpeg(ffmpeg: str, video: Path, poster: Path,
                frame: int, size: Optional[str]) -> tuple[bool, str]:
    """Extract a single frame → jpg. Returns (ok, stderr tail)."""
    # Use -vf 'select=eq(n\,N)' to grab the specific frame index; add scale
    # filter if requested. -frames:v 1 keeps output to one JPEG.
    vf = f"select=eq(n\\,{frame})"
    if size:
        vf = f"{vf},scale={size}:force_original_aspect_ratio=decrease"
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(video),
        "-vf", vf,
        "-vsync", "vfr",
        "-frames:v", "1",
        "-q:v", "3",
        str(poster),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except FileNotFoundError as e:
        return False, str(e)
    except subprocess.TimeoutExpired:
        return False, "ffmpeg timeout"
    if r.returncode != 0 or not poster.exists() or poster.stat().st_size == 0:
        tail = (r.stderr or "").strip().splitlines()[-3:]
        return False, "\n".join(tail)
    return True, ""


def find_posters(outputs_root: Path, video_name: str = "orbit.mp4",
                 poster_name: str = "poster.jpg") -> List[PosterJob]:
    """Discover every <outputs_root>/*/<video_name> and its poster target."""
    jobs: List[PosterJob] = []
    for scene_dir in sorted(p for p in outputs_root.iterdir() if p.is_dir()):
        video = scene_dir / video_name
        if not video.exists():
            continue
        jobs.append(PosterJob(
            scene=scene_dir.name,
            video=video,
            poster=scene_dir / poster_name,
        ))
    return jobs


def make_posters(outputs_root: str,
                 scene: Optional[str] = None,
                 force: bool = False,
                 frame: int = 0,
                 size: Optional[str] = "640:360",
                 ffmpeg: str = "ffmpeg",
                 video_name: str = "orbit.mp4",
                 poster_name: str = "poster.jpg") -> List[PosterJob]:
    """Extract poster.jpg for every scene under outputs_root."""
    root = Path(outputs_root).resolve()
    jobs = find_posters(root, video_name=video_name, poster_name=poster_name)
    if scene is not None:
        jobs = [j for j in jobs if j.scene == scene]
    if not jobs:
        print(f"[posters] no {video_name} under {root}")
        return jobs

    ffmpeg_path = shutil.which(ffmpeg) or ffmpeg
    for j in jobs:
        if j.poster.exists() and not force:
            j.skipped = True
            j.ok = True
            print(f"[posters] skip {j.scene}: poster exists")
            continue
        ok, err = _run_ffmpeg(ffmpeg_path, j.video, j.poster, frame=frame, size=size)
        j.ok = ok
        j.stderr_tail = err
        if ok:
            print(f"[posters] wrote {j.poster.relative_to(root)}")
        else:
            print(f"[posters] FAIL {j.scene}: {err}")
    return jobs


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent / "outputs"
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default=str(default_root))
    p.add_argument("--scene", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--size", default="640:360",
                   help="ffmpeg scale expr (WxH). Set to '' to skip scaling.")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--video", default="orbit.mp4")
    p.add_argument("--poster", default="poster.jpg")
    args = p.parse_args()
    make_posters(args.outputs, scene=args.scene, force=args.force,
                 frame=args.frame,
                 size=args.size or None,
                 ffmpeg=args.ffmpeg,
                 video_name=args.video,
                 poster_name=args.poster)


if __name__ == "__main__":
    main()
