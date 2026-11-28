"""Audit and summarize the fixed-SS SLAT condition-calibration matrix."""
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

OUT = ROOT / "outputs/bary4_experiment/slat_norm_fixed_ss"
RUNS = [
    ("s0", "aw_bary4_fixedss_s0_seed2025", "S0 OT", "ot_conds"),
    ("s1", "aw_bary4_fixedss_s1_seed2025", "S1 OT+norm", "ot_conds"),
    ("s2", "aw_bary4_fixedss_s2_seed2025", "S2 linear", "linear_conds"),
    ("s3", "aw_bary4_fixedss_s3_seed2025", "S3 linear+norm", "linear_conds"),
    ("s4", "aw_bary4_fixedss_s4_seed2025", "S4 blend_center", None),
]
PAIRS = [("s0", "s1", "ot_conds"), ("s2", "s3", "linear_conds")]
ROIS = ("city", "city_desert", "desert", "village", "city_forest", "center")


def _ply_count(path: Path) -> int:
    with path.open("rb") as f:
        for _ in range(64):
            line = f.readline().decode("ascii", errors="replace").strip()
            if line.startswith("element vertex"):
                return int(line.split()[-1])
    return -1


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pair_audit(a: Path, b: Path) -> dict:
    rows = []
    for i in range(25):
        x = torch.load(a / f"win_{i}.pt", map_location="cpu", weights_only=True).float()
        y = torch.load(b / f"win_{i}.pt", map_location="cpu", weights_only=True).float()
        x = x[0] if x.ndim == 3 else x
        y = y[0] if y.ndim == 3 else y
        xn, yn = x.norm(dim=-1), y.norm(dim=-1)
        cos = (x * y).sum(-1) / xn.clamp_min(1e-8) / yn.clamp_min(1e-8)
        rows.append({
            "window": i,
            "min_cosine": float(cos.min()),
            "mean_cosine": float(cos.mean()),
            "before_norm": float(xn.mean()),
            "after_norm": float(yn.mean()),
        })
    return {
        "n_windows": 25,
        "min_cosine": min(r["min_cosine"] for r in rows),
        "center_window": rows[12],
        "windows": rows,
    }


def _config_diff() -> dict:
    base = json.loads((ROOT / "outputs" / RUNS[0][1] / "config.json").read_text())
    out = {}
    for key, run, _label, _cache in RUNS:
        cfg = json.loads((ROOT / "outputs" / run / "config.json").read_text())
        morph = cfg.get("morphing") or {}
        base_m = base.get("morphing") or {}
        changed = {k: morph.get(k) for k in sorted(set(morph) | set(base_m)) if morph.get(k) != base_m.get(k)}
        out[key] = {
            "config_name": cfg.get("name"),
            "cond_fusion": morph.get("cond_fusion"),
            "condition_norm_restore": bool(morph.get("condition_norm_restore", False)),
            "ot_spatial": morph.get("ot_spatial"),
            "ot_condition_sigma": morph.get("ot_condition_sigma"),
            "blend_schedule": morph.get("blend_schedule"),
            "one_hot_at_anchors": morph.get("one_hot_at_anchors"),
            "seed": morph.get("seed"),
            "diff_vs_s0": changed,
        }
    return out


def _log_stats() -> dict:
    out = {}
    for key, _run, _label, _cache in RUNS:
        text = (OUT / f"{key}.log").read_text(errors="replace")
        scene = re.search(r"in ([0-9.]+)s", text)
        drop = re.search(r"dropped=(\d+) kept=(\d+)", text)
        out[key] = {
            "slat_decode_s": float(scene.group(1)) if scene else None,
            "dropped_underside": int(drop.group(1)) if drop else None,
            "kept_before_ground_align": int(drop.group(2)) if drop else None,
        }
    return out


def _montage(name: str, rows: list[tuple[str, str]]) -> None:
    cell = 320
    canvas = Image.new("RGB", (cell * len(RUNS), 36 + (cell + 28) * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (_key, run, label, _cache) in enumerate(RUNS):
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
    src = ROOT / "outputs/aw_bary4_ot_l0_seed2025/cache/world_coords.pt"
    hashes = {"src": _sha(src)}
    for key, run, _label, _cache in RUNS:
        hashes[key] = _sha(ROOT / "outputs" / run / "cache/world_coords.pt")
    (OUT / "coords_hash.json").write_text(json.dumps({
        "identical": len(set(hashes.values())) == 1,
        "sha256": hashes,
        "slat_seed": 2026,
        "note": "sample_slat_world_multidiffusion reseeds with config seed+1 immediately before torch.randn(N, in_channels=8). Fresh processes therefore share that noise. See input_hash.json.",
    }, indent=2))

    audits = {}
    for a, b, cache in PAIRS:
        audits[f"{a}_vs_{b}"] = _pair_audit(
            ROOT / "outputs" / f"aw_bary4_fixedss_{a}_seed2025/cache" / cache,
            ROOT / "outputs" / f"aw_bary4_fixedss_{b}_seed2025/cache" / cache,
        )
    (OUT / "direction_audit.json").write_text(json.dumps(audits, indent=2))
    (OUT / "config_diff.json").write_text(json.dumps(_config_diff(), indent=2))
    (OUT / "log_stats.json").write_text(json.dumps(_log_stats(), indent=2))

    metrics = {}
    for key, run, label, _cache in RUNS:
        root = ROOT / "outputs" / run
        render_run(root)
        ev = eval_run(root)
        rois = {}
        for roi in ROIS:
            img = np.asarray(Image.open(root / f"previews_detail/{roi}_top.png").convert("RGB"), dtype=float) / 255
            rois[roi] = {"mean_g_minus_r_all_pixels": float((img[:, :, 1] - img[:, :, 0]).mean())}
        ply = root / "gaussians_scene.ply"
        metrics[key] = {
            "label": label,
            "run": run,
            "g_minus_r": rois,
            "white_interior": (ev.get("holes") or {}).get("white_interior"),
            "side_dark": (ev.get("side") or {}).get("side_dark_px"),
            "seam_render": ev.get("seam_render"),
            "seam_ply": ev.get("seam_ply"),
            "mush": ev.get("mush"),
            "ss_n": ev.get("ss_n"),
            "n_gaussians": _ply_count(ply),
        }
        print(key, json.dumps({k: metrics[key][k] for k in ("g_minus_r", "white_interior", "side_dark", "mush")}, ensure_ascii=False), flush=True)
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
