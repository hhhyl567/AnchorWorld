"""Figures and metrics for the SS-barycenter / SLAT-blend stage matrix."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_world import eval_run
from scripts.make_bary4_detail_montage import font, render_run
from scripts.render_tile_previews import render_ply

OUT = ROOT / "outputs/bary4_experiment/ss_bary_slat_blend"
RUNS = [
    ("a", "aw_bary4_stage_a_seed2025", "A blend/blend"),
    ("b", "aw_bary4_stage_b_seed2025", "B OT/blend"),
    ("c", "aw_bary4_stage_c_seed2025", "C OT+norm/blend"),
]
ROIS = ("city", "city_desert", "desert", "village", "city_forest", "center")


def _ply_count(path: Path) -> int:
    with path.open("rb") as f:
        for _ in range(64):
            line = f.readline().decode("ascii", errors="replace").strip()
            if line.startswith("element vertex"):
                return int(line.split()[-1])
    return -1


def _log_stats() -> dict:
    out = {}
    for key, _run, _label in RUNS:
        text = (OUT / f"{key}.log").read_text(errors="replace")
        scene = re.search(r"total elapsed: ([0-9.]+)s", text)
        drop = re.search(r"dropped=(\d+) kept=(\d+)", text)
        out[key] = {
            "total_s": float(scene.group(1)) if scene else None,
            "dropped_underside": int(drop.group(1)) if drop else None,
            "kept_before_ground_align": int(drop.group(2)) if drop else None,
        }
    return out


def _montage(name: str, rows: list[tuple[str, str]]) -> None:
    cell = 360
    canvas = Image.new("RGB", (cell * len(RUNS), 36 + (cell + 28) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (_key, run, label) in enumerate(RUNS):
        draw.text((col * cell + 8, 8), label, font=font(16), fill="black")
        for row, (rel, caption) in enumerate(rows):
            im = Image.open(ROOT / "outputs" / run / rel).convert("RGB")
            im.thumbnail((cell, cell))
            y = 36 + row * (cell + 28)
            draw.text((col * cell + 8, y), caption, font=font(15), fill="black")
            canvas.paste(im, (col * cell + (cell - im.width) // 2, y + 22))
    canvas.save(OUT / name, quality=90)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "log_stats.json").write_text(json.dumps(_log_stats(), indent=2))
    metrics = {}
    for key, run, label in RUNS:
        root = ROOT / "outputs" / run
        ply = root / "gaussians_scene.ply"
        prev = root / "previews"
        if not (prev / "gaussians_scene_top.png").exists():
            render_ply(str(ply), str(prev), res=800, views="top,oblique,side", world_y_up=True)
        render_run(root)
        ev = eval_run(root)
        rois = {}
        for roi in ROIS:
            img = np.asarray(Image.open(root / f"previews_detail/{roi}_top.png").convert("RGB"), dtype=float) / 255
            rois[roi] = float((img[:, :, 1] - img[:, :, 0]).mean())
        seam = ev.get("seam_render") or {}
        metrics[key] = {
            "label": label,
            "run": run,
            "ss_n": ev.get("ss_n"),
            "n_gaussians": _ply_count(ply),
            "g_minus_r": rois,
            "white_interior": (ev.get("holes") or {}).get("white_interior"),
            "side_dark": (ev.get("side") or {}).get("side_dark_px"),
            "row_seam_ratio": seam.get("row_seam_ratio"),
            "col_seam_ratio": seam.get("col_seam_ratio"),
            "seam_ply": ev.get("seam_ply"),
            "mush": ev.get("mush"),
        }
        print(key, json.dumps({k: metrics[key][k] for k in ("ss_n", "n_gaussians", "g_minus_r", "white_interior", "side_dark", "mush")}, ensure_ascii=False), flush=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _montage("comparison_full.jpg", [
        ("previews/gaussians_scene_top.png", "俯视"),
        ("previews/gaussians_scene_oblique.png", "斜视"),
        ("previews/gaussians_scene_side.png", "侧视"),
    ])
    _montage("comparison_details.jpg", [
        (f"previews_detail/{roi}_top.png", roi) for roi in ("city", "city_desert", "desert", "village")
    ])
    _montage("comparison_details_extra.jpg", [
        (f"previews_detail/{roi}_top.png", roi) for roi in ("city_forest", "center")
    ])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
