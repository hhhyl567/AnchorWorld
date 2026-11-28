"""
redecode_from_coords.py —— 跳过 SS，用已有 world_coords.pt 重跑 SLAT + decode。

用于修正 tile 独占 AABB 后，不必重采样稀疏结构。

用法：
    python scripts/redecode_from_coords.py \\
        --src outputs/anchorworld_6x6_four_corners_text3d_tile_ot \\
        --out outputs/anchorworld_6x6_four_corners_text3d_tile64_ot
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="existing run with cache/world_coords.pt")
    ap.add_argument("--out", required=True, help="output run directory")
    ap.add_argument("--config", default="", help="override config json (default: src/config.json)")
    ap.add_argument(
        "--decode_mode",
        default="tile",
        choices=["tile", "core_halo", "overlap", "voronoi", "global", "center_blend", "seam_center", "logit_blend"],
        help="decode mode for the re-run (default tile)",
    )
    ap.add_argument(
        "--center_blend_band",
        type=float,
        default=4.0,
        help="center_blend: extra center-distance (voxels) that still blends; seam half-width ≈ band/2",
    )
    ap.add_argument(
        "--seam_center_band",
        type=float,
        default=8.0,
        help="seam_center: half-width (voxels) of the band re-decoded in a seam-centered 64³ crop",
    )
    ap.add_argument(
        "--center_blend_geometry",
        action="store_true",
        help="also average xyz/scale/rotation in the seam band (default: nearest-window geometry, blend color only)",
    )
    ap.add_argument(
        "--reuse_slat",
        action="store_true",
        help="skip SLAT sampling and reuse src/cache/world_slat.pt",
    )
    ap.add_argument(
        "--decode_overlap_ratio",
        type=float,
        default=None,
        help="override window overlap for decode only (e.g. 0.75 → denser 64³ crops). "
        "Sampling windows still follow config; requires --reuse_slat.",
    )
    ap.add_argument(
        "--logit_blend_sigma",
        type=float,
        default=16.0,
        help="logit_blend: planar Gaussian sigma in voxels (distance to window center)",
    )
    ap.add_argument(
        "--logit_blend_emit",
        default="overlap",
        choices=["overlap", "tile"],
        help="logit_blend emit: overlap=soft-Voronoi feather (default); tile=exclusive hard boards",
    )
    ap.add_argument(
        "--overlap_opacity_mode",
        default=None,
        choices=["multiply", "coverage"],
        help="soft-Voronoi opacity mode for overlap / logit_blend emit (default: config or multiply)",
    )
    ap.add_argument(
        "--overlap_kernel_sigma",
        type=float,
        default=None,
        help="soft-Voronoi temperature in tile units (default: config or 0.03; try 0.08–0.12)",
    )
    ap.add_argument(
        "--logit_blend_axis1_low_fade",
        type=float,
        default=None,
        help="logit_blend: fade fusion weight on local-y low edge (voxels; §0.22). 0=off",
    )
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = _ROOT / src
    out = Path(args.out)
    if not out.is_absolute():
        out = _ROOT / out

    coords_path = src / "cache" / "world_coords.pt"
    if not coords_path.is_file():
        raise SystemExit(f"missing {coords_path}")

    cfg_path = Path(args.config) if args.config else (src / "config.json")
    if not cfg_path.is_absolute() and args.config:
        cfg_path = _ROOT / cfg_path
    if not cfg_path.is_file():
        # fall back to configs/<name>.json
        alt = _ROOT / "configs" / f"{src.name}.json"
        cfg_path = alt if alt.is_file() else cfg_path
    if not cfg_path.is_file():
        raise SystemExit(f"missing config for {src}")

    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    out.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    (out / "debug").mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_path, out / "config.json")
    # reuse SS coords (+ zs if present)
    shutil.copy2(coords_path, out / "cache" / "world_coords.pt")
    zs = src / "cache" / "world_zs.pt"
    if zs.is_file():
        shutil.copy2(zs, out / "cache" / "world_zs.pt")
    # copy per-anchor caches + ot_conds
    for p in (src / "cache").iterdir():
        if p.is_dir():
            dst = out / "cache" / p.name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(p, dst)
    # copy anchors preview images if any
    if (src / "anchors").is_dir():
        if (out / "anchors").exists():
            shutil.rmtree(out / "anchors")
        shutil.copytree(src / "anchors", out / "anchors")
    plan_src = src / "debug" / "anchorworld_plan.json"
    if plan_src.is_file():
        shutil.copy2(plan_src, out / "debug" / "anchorworld_plan.json")

    from pipeline import build_anchorworld as baw
    from core.anchorworld.window_morph import (
        anchors_to_planar_world,
        build_window_plan,
    )
    from core.anchorworld.world_multidiffusion import run_strict_anchorworld

    aw = cfg.get("anchorworld") or {}
    morph_cfg = dict(cfg.get("morphing") or {})
    morph_cfg["decode_mode"] = args.decode_mode
    morph_cfg["center_blend_band"] = float(args.center_blend_band)
    morph_cfg["center_blend_geometry"] = bool(args.center_blend_geometry)
    morph_cfg["seam_center_band"] = float(args.seam_center_band)
    morph_cfg["logit_blend_sigma"] = float(args.logit_blend_sigma)
    morph_cfg["logit_blend_emit"] = str(args.logit_blend_emit)
    if args.overlap_opacity_mode is not None:
        morph_cfg["overlap_opacity_mode"] = str(args.overlap_opacity_mode)
    if args.overlap_kernel_sigma is not None:
        morph_cfg["overlap_kernel_sigma"] = float(args.overlap_kernel_sigma)
    if args.logit_blend_axis1_low_fade is not None:
        morph_cfg["logit_blend_axis1_low_fade"] = float(args.logit_blend_axis1_low_fade)

    window_size = int(aw.get("window_size", 64))
    overlap_ratio = float(aw.get("overlap_ratio", 0.5))
    decode_overlap_ratio = (
        float(args.decode_overlap_ratio)
        if args.decode_overlap_ratio is not None
        else overlap_ratio
    )
    if args.decode_overlap_ratio is not None and not args.reuse_slat:
        raise SystemExit("--decode_overlap_ratio requires --reuse_slat (decode-only denser grid)")
    sigma = float(aw.get("sigma", 48.0))
    tile_span = float(aw.get("tile_span", 1.0))
    voxel_to_world = float(aw.get("voxel_to_world", tile_span / window_size))
    sigma_planar = sigma * voxel_to_world
    run_seed = int(morph_cfg.get("seed", 42))

    W, H = int(cfg["grid"]["w"]), int(cfg["grid"]["h"])
    sample_overlap = overlap_ratio
    # World voxel size must match the SS/SLAT that produced world_coords.
    world, _sample_windows = build_window_plan(
        W, H, window_size=window_size, overlap_ratio=sample_overlap
    )
    border_pad = int(aw.get("border_pad", 0))
    if border_pad:
        _stride_v = max(1, int(round(window_size * (1.0 - overlap_ratio))))
        if border_pad % _stride_v != 0:
            raise SystemExit(f"border_pad={border_pad} 必须是 stride={_stride_v} 的整数倍")
        world = (world[0] + 2 * border_pad, world[1] + 2 * border_pad, world[2])
    if abs(decode_overlap_ratio - sample_overlap) < 1e-9:
        windows = _sample_windows
    else:
        from core.anchorworld.window_grid import build_overlapping_windows

        windows = build_overlapping_windows(
            world, window_size=window_size, overlap_ratio=decode_overlap_ratio
        )
        print(
            f"[redecode] denser decode windows: overlap {sample_overlap}→{decode_overlap_ratio} "
            f"n={len(windows)} (sample grid was {W}x{H})"
        )
    if border_pad:
        from core.anchorworld.window_grid import build_overlapping_windows

        windows = build_overlapping_windows(
            world, window_size=window_size, overlap_ratio=decode_overlap_ratio
        )
        print(f"[redecode] border_pad={border_pad}: 窗口 {len(windows)}（含 margin 环）")
    morph_cfg["decode_overlap_ratio"] = decode_overlap_ratio

    # Resolve anchors from config (text)
    cond_mode = str(aw.get("cond_mode") or cfg.get("cond_mode") or "text").lower()
    if cond_mode != "text":
        raise SystemExit("redecode script currently supports text cond_mode only")

    from core.trellis_text import load_trellis_text_pipeline
    from core.anchor_encoder import encode_text_anchors_to_cache

    anchor_entries = baw._resolve_text_anchors(cfg, str(out))
    anchor_positions = {a["id"]: tuple(a["position"]) for a in anchor_entries}
    anchor_ids, planar = anchors_to_planar_world(
        anchor_positions,
        window_size=window_size,
        overlap_ratio=sample_overlap,
        voxel_to_world=voxel_to_world,
    )

    print("[redecode] loading TRELLIS text pipeline ...")
    pipeline = load_trellis_text_pipeline()
    print("[redecode] loading / refreshing text anchor caches ...")
    anchor_caches = encode_text_anchors_to_cache(
        pipeline=pipeline,
        anchor_configs=anchor_entries,
        cache_dir=str(out / "cache"),
        seed=run_seed,
        run_solo=False,
        solo_sampler_params={},
    )

    # Optional filaments (same construction as build_anchorworld) so the reused
    # coords can be re-decoded without re-running SS.
    filaments_cfg = None
    fil_raw = cfg.get("filaments") or aw.get("filaments")
    if fil_raw:
        if not fil_raw.get("image"):
            raise SystemExit("filaments.image is required when filaments is configured")
        if not fil_raw.get("classes"):
            raise SystemExit("filaments.classes (≥1 {name,color,prompt}) is required")
        _config_dir = os.path.dirname(os.path.abspath(cfg_path))
        _proj_root = os.path.abspath(os.path.join(_config_dir, ".."))

        def _resolve_rel(path: str) -> str:
            if os.path.isabs(path):
                return path
            cand = os.path.join(_config_dir, path)
            return cand if os.path.exists(cand) else os.path.join(_proj_root, path)

        filaments_cfg = {
            "image": _resolve_rel(fil_raw["image"]),
            "flip_y": bool(fil_raw.get("flip_y", True)),
            "feather_frac": float(fil_raw.get("feather_frac", 0.012)),
            "color_tol": float(fil_raw.get("color_tol", 0.25)),
            "mode": str(fil_raw.get("mode", "mix")),
            "gain": float(fil_raw.get("gain", 2.0)),
            "posterior": fil_raw.get("posterior"),
            "classes": fil_raw["classes"],
        }
        print(
            f"[redecode] filaments: classes={[c.get('name') for c in filaments_cfg['classes']]} "
            f"mode={filaments_cfg['mode']}"
        )

    coords = torch.load(out / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    reuse_slat = None
    if args.reuse_slat:
        slat_path = src / "cache" / "world_slat.pt"
        if not slat_path.is_file():
            raise SystemExit(f"missing {slat_path}")
        reuse_slat = torch.load(slat_path, map_location="cpu", weights_only=True)
        print(f"[redecode] reuse SLAT feats={tuple(reuse_slat['feats'].shape)}")
    print(f"[redecode] coords N={coords.shape[0]} → SLAT + {args.decode_mode} decode → {out}")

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
        overlap_ratio=decode_overlap_ratio,
        flip_y=bool(aw.get("flip_y", True)),
        prune_threshold=float(aw.get("prune_threshold", 1e-3)),
        anchor_grid_positions=anchor_positions,
        reuse_coords=coords,
        reuse_slat=reuse_slat,
        filaments_cfg=filaments_cfg,
        border_pad=border_pad,
    )
    print(f"[redecode] scene {scene_ply} in {time.perf_counter() - t0:.1f}s")

    # stamp
    meta_path = os.path.splitext(scene_ply)[0] + "_meta.json"
    try:
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8")) if Path(meta_path).is_file() else {}
        meta["tile_aabb"] = "size_aligned_64"
        meta["redecode_from"] = str(src)
        meta["skipped_ss"] = True
        Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except OSError as e:
        print(f"[redecode] warn meta: {e}")

    from core.slat_utils import ply_to_splat

    splat_path = str(out / "gaussians_scene.splat")
    ply_to_splat(scene_ply, splat_path)
    print(f"[redecode] splat → {splat_path}")

    # previews
    from scripts.render_tile_previews import render_ply

    prev = out / "previews"
    render_ply(scene_ply, str(prev), res=800, views="top,high,oblique,oblique2,low,side,side_neg,front,back", world_y_up=True)
    # SS previews from coords
    from scripts.render_ss_voxel_previews import render_run

    render_run(out, views=["top", "high", "oblique", "oblique2", "low", "side", "side_neg", "front", "back"], res=800)
    print("[redecode] done")


if __name__ == "__main__":
    main()
