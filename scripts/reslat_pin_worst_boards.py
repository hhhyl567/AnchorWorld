#!/usr/bin/env python3
"""Re-run SLAT on the worst white-hole boards, pinning each to its nearest anchor.

Keeps ``cache/world_coords.pt`` from ``--src``, re-samples SLAT with
``slat_pin_windows`` derived from the top-view white-hole heatmap, then
re-decodes.

Usage:
  python scripts/reslat_pin_worst_boards.py \\
    --src outputs/aw_daycity_four_thin_seed7 \\
    --out outputs/aw_daycity_four_adapin_seed7 \\
    --thresh 200 --top_k 5
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from core import _env  # noqa: F401


def _nearest_anchor(ix: int, iy: int, anchors: list[dict]) -> str:
    best, best_d = anchors[0]["id"], 1e18
    for a in anchors:
        ax, ay = a["position"]
        d = (ix - ax) ** 2 + (iy - ay) ** 2
        if d < best_d:
            best_d = d
            best = a["id"]
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresh", type=int, default=200)
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()

    from scripts.eval_world import eval_run
    from pipeline import build_anchorworld as baw
    from core.anchorworld.window_morph import anchors_to_planar_world, build_window_plan
    from core.anchorworld.world_multidiffusion import run_strict_anchorworld
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchor_encoder import encode_text_anchors_to_cache
    from core.slat_utils import ply_to_splat
    from scripts.render_tile_previews import render_ply

    src = Path(args.src)
    if not src.is_absolute():
        src = _ROOT / src
    out = Path(args.out)
    if not out.is_absolute():
        out = _ROOT / out

    r = eval_run(src)
    boards = (r.get("holes") or {}).get("board_white")
    if not boards:
        raise SystemExit("no board_white (need previews/gaussians_scene_top.png)")

    cfg = json.loads((src / "config.json").read_text())
    anchors = cfg["anchors"]
    ranked = []
    for iy, row in enumerate(boards):
        for ix, n in enumerate(row):
            if int(n) >= int(args.thresh):
                ranked.append((int(n), ix, iy))
    ranked.sort(reverse=True)
    ranked = ranked[: int(args.top_k)]
    if not ranked:
        print(f"[adapin] no boards with white>={args.thresh}; nothing to do")
        # Soft-skip: copy src → out so pipelines can chain without failing.
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(src, out, ignore=shutil.ignore_patterns("previews_ss"))
        print(f"[adapin] copied {src} → {out}")
        return

    pins = []
    for n, ix, iy in ranked:
        aid = _nearest_anchor(ix, iy, anchors)
        pins.append({"pos": [ix, iy], "anchor": aid})
        print(f"[adapin] board ({ix},{iy}) white={n} → {aid}")

    cfg["name"] = out.name
    morph_cfg = dict(cfg.get("morphing") or {})
    morph_cfg["slat_pin_windows"] = pins
    cfg["morphing"] = morph_cfg

    aw = cfg.get("anchorworld") or {}
    window_size = int(aw.get("window_size", 64))
    overlap_ratio = float(aw.get("overlap_ratio", 0.5))
    sigma = float(aw.get("sigma", 48.0))
    tile_span = float(aw.get("tile_span", 1.0))
    voxel_to_world = float(aw.get("voxel_to_world", tile_span / window_size))
    sigma_planar = sigma * voxel_to_world
    run_seed = int(morph_cfg.get("seed", 42))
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

    print("[adapin] loading TRELLIS ...")
    pipeline = load_trellis_text_pipeline()
    anchor_caches = encode_text_anchors_to_cache(
        pipeline=pipeline,
        anchor_configs=anchor_entries,
        cache_dir=str(out / "cache"),
        seed=run_seed,
        run_solo=False,
        solo_sampler_params={},
    )
    coords = torch.load(out / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    print(f"[adapin] reuse SS N={coords.shape[0]}; re-SLAT with {len(pins)} pins")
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
        morphing_params=morph_cfg,
        seed=run_seed,
        voxel_to_world=voxel_to_world,
        tile_span=tile_span,
        overlap_ratio=overlap_ratio,
        flip_y=bool(aw.get("flip_y", True)),
        prune_threshold=float(aw.get("prune_threshold", 1e-3)),
        anchor_grid_positions=anchor_positions,
        reuse_coords=coords,
        reuse_slat=None,
    )
    print(f"[adapin] scene {scene_ply} in {time.perf_counter() - t0:.1f}s")
    ply_to_splat(scene_ply, str(out / "gaussians_scene.splat"))
    render_ply(
        scene_ply,
        str(out / "previews"),
        res=800,
        views="top,side,oblique",
        world_y_up=True,
    )


if __name__ == "__main__":
    main()
