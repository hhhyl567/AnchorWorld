"""postprocess_run：标准后处理链一条命令跑完（无类特化）。

链（2026-10-18 定档，详见 开发/topo_explore.md）：
    repair_band_ring        几何修复（白环/空洞 inpainting）
    → solidify_band_surface 表面固化（弱发射逐柱增益均衡）
    → harmonize_band_env    外观本地化（环境抽样参考 + 缓冲带融合）
    每步产物渲染对应 previews_* 目录。

幂等：产物已存在且未加 --force 时跳过该步（渲染目录有 PNG 即视为完成）。
用法: python scripts/postprocess_run.py outputs/<run> [--force] [--no-render]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def _run(cmd: list[str], tag: str) -> None:
    print(f"[postprocess] {tag}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise SystemExit(f"[postprocess] {tag} 失败 exit={proc.returncode}")


def _render(ply: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _run([PY, "scripts/render_tile_previews.py", "-p", str(ply), "-o", str(out_dir)],
         f"render {out_dir.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--force", action="store_true", help="已有产物也重跑")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--harmonize", action="store_true", default=True)
    args = ap.parse_args()

    run = Path(args.run)
    if not (run / "gaussians_scene.ply").is_file():
        raise SystemExit(f"{run} 缺 gaussians_scene.ply")

    ringfix = run / "gaussians_scene_ringfix.ply"
    solid = run / "gaussians_scene_solid.ply"
    harm = run / "gaussians_scene_harm.ply"

    if args.force or not ringfix.is_file():
        _run([PY, "scripts/repair_band_ring.py", str(run)], "ringfix")
    if not args.no_render:
        d = run / "previews_ringfix"
        if args.force or not d.is_dir() or not any(d.glob("*.png")):
            _render(ringfix, d)

    if args.force or not solid.is_file():
        _run([PY, "scripts/solidify_band_surface.py", str(run)], "solidify")
    if not args.no_render:
        d = run / "previews_solid"
        if args.force or not d.is_dir() or not any(d.glob("*.png")):
            _render(solid, d)

    if args.harmonize:
        if args.force or not harm.is_file():
            _run([PY, "scripts/harmonize_band_env.py", str(run),
                  "--ply", solid.name, "--out", harm.name,
                  "--dump-ref", str(run / "env_ref_palette.png")], "harmonize")
        if not args.no_render:
            d = run / "previews_harm"
            if args.force or not d.is_dir() or not any(d.glob("*.png")):
                _render(harm, d)

    print("[postprocess] done", flush=True)


if __name__ == "__main__":
    main()
