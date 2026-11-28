#!/usr/bin/env python3
"""Figures and metrics for A/D/B/E OT stage factorial."""
from __future__ import annotations

import hashlib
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

OUT = ROOT / "outputs/bary4_experiment/ot_stage_factorial"
RUNS = [
    ("a", "aw_bary4_stage_a_seed2025", "A blend/blend", "reuse"),
    ("d", "aw_bary4_stage_d_seed2025", "D blend/OT", "new"),
    ("b", "aw_bary4_stage_b_seed2025", "B OT/blend", "reuse"),
    ("e", "aw_bary4_stage_e_seed2025", "E OT/OT", "new"),
]
ROIS = ("city", "city_desert", "desert", "village", "city_forest", "center")


def _ply_count(path: Path) -> int:
    with path.open("rb") as f:
        for _ in range(64):
            line = f.readline().decode("ascii", errors="replace").strip()
            if line.startswith("element vertex"):
                return int(line.split()[-1])
    return -1


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _coords_audit() -> dict:
    a = ROOT / "outputs/aw_bary4_stage_a_seed2025/cache/world_coords.pt"
    d = ROOT / "outputs/aw_bary4_stage_d_seed2025/cache/world_coords.pt"
    b = ROOT / "outputs/aw_bary4_stage_b_seed2025/cache/world_coords.pt"
    e = ROOT / "outputs/aw_bary4_stage_e_seed2025/cache/world_coords.pt"
    out = {}
    for name, p in (("a", a), ("d", d), ("b", b), ("e", e)):
        if p.is_file():
            t = torch.load(p, map_location="cpu", weights_only=True)
            out[name] = {"n": int(t.shape[0]), "sha256": _sha_file(p)}
    out["a_eq_d"] = out.get("a", {}).get("sha256") == out.get("d", {}).get("sha256")
    out["b_eq_e"] = out.get("b", {}).get("sha256") == out.get("e", {}).get("sha256")
    return out


def _log_stats() -> dict:
    out = {}
    for key, run, _label, _src in RUNS:
        candidates = [
            OUT / f"{key}.log",
            ROOT / f"outputs/bary4_experiment/ss_bary_slat_blend/{key}.log",
        ]
        text = ""
        for c in candidates:
            if c.is_file():
                text = c.read_text(errors="replace")
                break
        scene = re.search(r"(?:total elapsed|done .* in):?\s*([0-9.]+)s", text)
        if not scene:
            scene = re.search(r"in ([0-9.]+)s", text)
        drop = re.search(r"dropped=(\d+) kept=(\d+)", text)
        stage = re.search(r"stage ss_cond_fusion=(\S+) slat_cond_fusion=(\S+)", text)
        ot = re.search(r"spatial_ot.*?iterations=(\d+) objective=([0-9.]+)->([0-9.]+)", text)
        out[key] = {
            "total_s": float(scene.group(1)) if scene else None,
            "dropped_underside": int(drop.group(1)) if drop else None,
            "kept_before_ground_align": int(drop.group(2)) if drop else None,
            "ss_fusion": stage.group(1) if stage else None,
            "slat_fusion": stage.group(2) if stage else None,
            "ot_iters": int(ot.group(1)) if ot else None,
            "ot_obj": [float(ot.group(2)), float(ot.group(3))] if ot else None,
        }
    return out


def _montage(name: str, rows: list[tuple[str, str]]) -> None:
    cell = 360
    canvas = Image.new("RGB", (cell * len(RUNS), 36 + (cell + 28) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (_key, run, label, _src) in enumerate(RUNS):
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
    coords = _coords_audit()
    (OUT / "coords_hash.json").write_text(json.dumps(coords, indent=2))
    (OUT / "log_stats.json").write_text(json.dumps(_log_stats(), indent=2))
    metrics = {}
    for key, run, label, src in RUNS:
        root = ROOT / "outputs" / run
        ply = root / "gaussians_scene.ply"
        if not ply.is_file():
            raise SystemExit(f"missing {ply}")
        prev = root / "previews"
        if not (prev / "gaussians_scene_top.png").exists():
            render_ply(str(ply), str(prev), res=800, views="top,oblique,side", world_y_up=True)
        render_run(root)
        # also oblique details
        for roi in ROIS:
            top = root / f"previews_detail/{roi}_top.png"
            obl = root / f"previews_detail/{roi}_oblique.png"
            if not obl.exists() and top.exists():
                pass  # render_run should create both
        ev = eval_run(root)
        rois = {}
        for roi in ROIS:
            img = np.asarray(Image.open(root / f"previews_detail/{roi}_top.png").convert("RGB"), dtype=float) / 255
            rois[roi] = float((img[:, :, 1] - img[:, :, 0]).mean())
        seam = ev.get("seam_render") or {}
        metrics[key] = {
            "label": label,
            "run": run,
            "source": src,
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
        print(key, json.dumps({k: metrics[key][k] for k in ("ss_n", "n_gaussians", "g_minus_r", "white_interior", "side_dark")}, ensure_ascii=False), flush=True)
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
    _montage("comparison_details_oblique.jpg", [
        (f"previews_detail/{roi}_oblique.png", f"{roi} oblique")
        for roi in ("city", "city_desert", "desert", "center")
    ])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
