#!/usr/bin/env python3
"""Reuse SS coords; re-sample SLAT with a new seed (white-hole seed probe).

Usage:
  python scripts/reslat_seed_sweep.py \\
    --src outputs/aw_daycity_four_mid_seed7 \\
    --out_prefix outputs/aw_daycity_four_mid_slat \\
    --seeds 100,2025,999
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from core import _env  # noqa: F401


def _run_one(src: Path, out: Path, slat_seed: int) -> dict:
    from pipeline import build_anchorworld as baw
    from core.anchorworld.window_morph import anchors_to_planar_world, build_window_plan
    from core.anchorworld.world_multidiffusion import run_strict_anchorworld
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchor_encoder import encode_text_anchors_to_cache
    from core.slat_utils import ply_to_splat
    from scripts.render_tile_previews import render_ply
    from scripts.eval_world import eval_run

    cfg = json.loads((src / "config.json").read_text())
    cfg["name"] = out.name
    morph = dict(cfg.get("morphing") or {})
    # Keep SS seed in morph for logging; SLAT uses seed+1 inside run_strict.
    # We override by passing seed=slat_seed-1 so internal SLAT uses slat_seed.
    morph["seed"] = int(slat_seed) - 1
    morph.pop("slat_pin_windows", None)
    cfg["morphing"] = morph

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
        seed=int(slat_seed) - 1,
        run_solo=False,
        solo_sampler_params={},
    )
    coords = torch.load(out / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    print(f"[slat_seed] out={out.name} slat_seed={slat_seed} N={coords.shape[0]}")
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
        seed=int(slat_seed) - 1,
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
    print(f"[slat_seed] {out.name}: white={white} in {time.perf_counter() - t0:.1f}s")
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--seeds", default="100,2025,999")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = _ROOT / src
    seeds = [int(x) for x in str(args.seeds).split(",") if x.strip()]
    rows = []
    for s in seeds:
        out = _ROOT / f"{args.out_prefix}_s{s}"
        if not out.is_absolute() and not str(args.out_prefix).startswith("/"):
            out = _ROOT / f"{args.out_prefix}_s{s}"
        # out_prefix may be absolute-ish path relative
        out = Path(args.out_prefix + f"_s{s}")
        if not out.is_absolute():
            out = _ROOT / out
        rows.append(_run_one(src, out, s))
    whites = sorted(
        int((r.get("holes") or {}).get("white_interior") or 10**9) for r in rows
    )
    print(
        f"[slat_seed] sweep min={whites[0]} med={whites[len(whites)//2]} "
        f"max={whites[-1]}"
    )


if __name__ == "__main__":
    main()
