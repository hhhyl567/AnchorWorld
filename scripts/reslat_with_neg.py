#!/usr/bin/env python3
"""Reuse SS coords; re-sample SLAT with optional neg_prompt_slat.

Usage:
  python scripts/reslat_with_neg.py \\
    --src outputs/aw_daycity_four_thin_seed42 \\
    --out outputs/aw_daycity_four_thin_neg_seed42 \\
    --neg "floating white spheres, empty white blobs, blank white patches, ..."
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from core import _env  # noqa: F401


def _seed_from_name(path: Path) -> int | None:
    m = re.search(r"_seed(\d+)$", path.name)
    return int(m.group(1)) if m else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--neg", default="", help="SLAT CFG negative prompt; empty keeps TRELLIS null")
    ap.add_argument("--slat_steps", type=int, default=None, help="Override morphing.slat_steps")
    ap.add_argument("--seed", type=int, default=None, help="Override morph seed (SS+SLAT)")
    ap.add_argument("--cfg", type=float, default=None, help="Override morphing.cfg_strength")
    ap.add_argument(
        "--neg_scope",
        default="all",
        choices=("all", "blend", "mid"),
        help="all | blend (non-corner) | mid (interior grid only)",
    )
    args = ap.parse_args()

    from pipeline import build_anchorworld as baw
    from core.anchorworld.window_morph import anchors_to_planar_world, build_window_plan
    from core.anchorworld.world_multidiffusion import run_strict_anchorworld
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchor_encoder import encode_text_anchors_to_cache
    from core.slat_utils import ply_to_splat
    from scripts.render_tile_previews import render_ply
    from scripts.eval_world import eval_run

    src = Path(args.src)
    out = Path(args.out)
    cfg = json.loads((src / "config.json").read_text())
    cfg["name"] = out.name
    morph = dict(cfg.get("morphing") or {})
    # Prefer CLI --seed; else dirname *_seedN (many thin_* configs wrongly store seed=42).
    inferred = _seed_from_name(src) or _seed_from_name(out)
    if args.seed is not None:
        morph["seed"] = int(args.seed)
    elif inferred is not None:
        morph["seed"] = int(inferred)
    if args.cfg is not None:
        morph["cfg_strength"] = float(args.cfg)
    if args.slat_steps is not None:
        morph["slat_steps"] = int(args.slat_steps)
    if args.neg:
        morph["neg_prompt_slat"] = str(args.neg)
        morph["neg_prompt_slat_scope"] = str(args.neg_scope)
    else:
        morph.pop("neg_prompt_slat", None)
    morph.pop("slat_pin_windows", None)
    cfg["morphing"] = morph
    seed = int(morph.get("seed", 42))

    aw = cfg.get("anchorworld") or {}
    window_size = int(aw.get("window_size", 64))
    overlap_ratio = float(aw.get("overlap_ratio", 0.5))
    sigma = float(aw.get("sigma", 48.0))
    tile_span = float(aw.get("tile_span", 1.0))
    voxel_to_world = float(aw.get("voxel_to_world", tile_span / window_size))
    sigma_planar = sigma * voxel_to_world
    W, H = int(cfg["grid"]["w"]), int(cfg["grid"]["h"])
    world, windows = build_window_plan(W, H, window_size=window_size, overlap_ratio=overlap_ratio)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "cache").mkdir()
    (out / "debug").mkdir(exist_ok=True)
    shutil.copy2(src / "cache" / "world_coords.pt", out / "cache" / "world_coords.pt")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if (src / "anchors").is_dir():
        shutil.copytree(src / "anchors", out / "anchors")

    anchor_entries = baw._resolve_text_anchors(cfg, str(out))
    anchor_positions = {a["id"]: tuple(a["position"]) for a in anchor_entries}
    anchor_ids, planar = anchors_to_planar_world(
        anchor_positions,
        window_size=window_size,
        overlap_ratio=overlap_ratio,
        voxel_to_world=voxel_to_world,
    )
    pipeline = load_trellis_text_pipeline()
    anchor_caches = encode_text_anchors_to_cache(
        pipeline=pipeline,
        anchor_configs=anchor_entries,
        cache_dir=str(out / "cache"),
        seed=seed,
        run_solo=False,
        solo_sampler_params={},
    )
    coords = torch.load(out / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    print(f"[neg_slat] out={out.name} seed={seed} N={coords.shape[0]}")
    print(
        f"[neg_slat] slat_steps={morph.get('slat_steps')} "
        f"scope={args.neg_scope} neg={(args.neg or 'null')[:80]}"
    )
    t0 = time.perf_counter()
    scene_ply = run_strict_anchorworld(
        pipeline=pipeline,
        anchor_caches=anchor_caches,
        anchor_ids=anchor_ids,
        anchors_planar=planar,
        windows=windows,
        world_voxel=world,
        out_dir=str(out),
        sigma=sigma_planar,
        morphing_params=morph,
        seed=seed,
        voxel_to_world=voxel_to_world,
        tile_span=tile_span,
        overlap_ratio=overlap_ratio,
        flip_y=bool(aw.get("flip_y", True)),
        prune_threshold=float(aw.get("prune_threshold", 1e-3)),
        anchor_grid_positions=anchor_positions,
        reuse_coords=coords,
        reuse_slat=None,
    )
    ply_to_splat(scene_ply, str(out / "gaussians_scene.splat"))
    render_ply(scene_ply, str(out / "previews"), res=800, views="top,side", world_y_up=True)
    r = eval_run(out)
    white = (r.get("holes") or {}).get("white_interior")
    print(f"[neg_slat] {out.name}: white={white} in {time.perf_counter() - t0:.1f}s")
    print(json.dumps({"run": out.name, "white_interior": white,
                      "board_white_max": (r.get("holes") or {}).get("board_white_max"),
                      "holes": r.get("holes")}, indent=2))


if __name__ == "__main__":
    main()
