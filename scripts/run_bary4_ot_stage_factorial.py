#!/usr/bin/env python3
"""SS blend→SLAT OT factorial (D/E): reuse stage A/B coords, re-sample SLAT only.

Handbook §2026-10-18 【OT 特性】. Does not overwrite existing out dirs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from core import _env  # noqa: F401

EXP = _ROOT / "outputs" / "bary4_experiment" / "ot_stage_factorial"

# (key, out_name, config, ss_src_run, ss_source_label)
JOBS = {
    "d": (
        "aw_bary4_stage_d_seed2025",
        "configs/aw_bary4_stage_d_seed2025.json",
        "aw_bary4_stage_a_seed2025",
        "blend_center SS from stage_a",
    ),
    "e": (
        "aw_bary4_stage_e_seed2025",
        "configs/aw_bary4_stage_e_seed2025.json",
        "aw_bary4_stage_b_seed2025",
        "OT λ=0 SS from stage_b",
    ),
}


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _run_one(key: str) -> dict:
    from pipeline import build_anchorworld as baw
    from core.anchorworld.window_morph import anchors_to_planar_world, build_window_plan
    from core.anchorworld.world_multidiffusion import run_strict_anchorworld
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchor_encoder import encode_text_anchors_to_cache
    from core.slat_utils import ply_to_splat
    from scripts.render_tile_previews import render_ply

    out_name, cfg_rel, src_name, ss_label = JOBS[key]
    cfg_path = _ROOT / cfg_rel
    src = _ROOT / "outputs" / src_name
    out = _ROOT / "outputs" / out_name
    coords_src = src / "cache" / "world_coords.pt"
    if not coords_src.is_file():
        raise SystemExit(f"missing {coords_src}")
    if out.exists() and (out / "gaussians_scene.ply").is_file():
        raise SystemExit(f"refuse overwrite existing complete run: {out}")
    if out.exists():
        shutil.rmtree(out)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["name"] = out_name
    morph = dict(cfg.get("morphing") or {})
    aw = cfg.get("anchorworld") or {}

    out.mkdir(parents=True)
    (out / "cache").mkdir()
    (out / "debug").mkdir()
    shutil.copy2(coords_src, out / "cache" / "world_coords.pt")
    zs = src / "cache" / "world_zs.pt"
    if zs.is_file():
        shutil.copy2(zs, out / "cache" / "world_zs.pt")
    if (src / "anchors").is_dir():
        shutil.copytree(src / "anchors", out / "anchors")
    plan = src / "debug" / "anchorworld_plan.json"
    if plan.is_file():
        shutil.copy2(plan, out / "debug" / "anchorworld_plan.json")
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    window_size = int(aw.get("window_size", 64))
    overlap_ratio = float(aw.get("overlap_ratio", 0.5))
    sigma = float(aw.get("sigma", 48.0))
    tile_span = float(aw.get("tile_span", 1.0))
    voxel_to_world = float(aw.get("voxel_to_world", tile_span / window_size))
    sigma_planar = sigma * voxel_to_world
    seed = int(morph.get("seed", 2025))
    W, H = int(cfg["grid"]["w"]), int(cfg["grid"]["h"])
    world, windows = build_window_plan(W, H, window_size=window_size, overlap_ratio=overlap_ratio)

    anchor_entries = baw._resolve_text_anchors(cfg, str(out))
    anchor_positions = {a["id"]: tuple(a["position"]) for a in anchor_entries}
    anchor_ids, planar = anchors_to_planar_world(
        anchor_positions,
        window_size=window_size,
        overlap_ratio=overlap_ratio,
        voxel_to_world=voxel_to_world,
    )

    print(f"[factorial] key={key} out={out_name} ss_src={src_name} ({ss_label})")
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
    coords_sha = _sha_file(coords_src)
    assert _sha_file(out / "cache" / "world_coords.pt") == coords_sha

    manifest = {
        "key": key,
        "run": out_name,
        "ss_source_run": src_name,
        "ss_source_label": ss_label,
        "ss_coords_sha256": coords_sha,
        "ss_coords_n": int(coords.shape[0]),
        "config": cfg_rel,
        "morphing": {
            "ss_cond_fusion": morph.get("ss_cond_fusion"),
            "slat_cond_fusion": morph.get("slat_cond_fusion"),
            "condition_norm_restore": morph.get("condition_norm_restore"),
            "slat_coord_noise": morph.get("slat_coord_noise"),
            "seed": seed,
            "ot_spatial": morph.get("ot_spatial"),
        },
        "skipped_ss": True,
        "reuse_slat": False,
    }
    (out / "debug" / "ot_stage_factorial_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / f"{key}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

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
    elapsed = time.perf_counter() - t0
    ply_to_splat(scene_ply, str(out / "gaussians_scene.splat"))
    render_ply(scene_ply, str(out / "previews"), res=800, views="top,oblique,side", world_y_up=True)

    # Noise audit vs SS source (same coords → same coord-indexed noise)
    noise_path = out / "cache" / "slat_init_noise.pt"
    src_noise = src / "cache" / "slat_init_noise.pt"
    audit = {"elapsed_s": elapsed, "coords_sha256": coords_sha}
    if noise_path.is_file() and src_noise.is_file():
        n_out = torch.load(noise_path, map_location="cpu", weights_only=True)
        n_src = torch.load(src_noise, map_location="cpu", weights_only=True)
        f_out = n_out["feats"] if isinstance(n_out, dict) else n_out
        f_src = n_src["feats"] if isinstance(n_src, dict) else n_src
        c_out = n_out["coords"] if isinstance(n_out, dict) else coords
        c_src = n_src["coords"] if isinstance(n_src, dict) else coords
        audit["slat_noise_sha_out"] = _sha_tensor(f_out)
        audit["slat_noise_sha_src"] = _sha_tensor(f_src)
        audit["slat_noise_equal"] = bool(torch.equal(f_out, f_src) and torch.equal(c_out, c_src))
        # Intersection check (same for A/D; B/E)
        audit["coords_equal_to_src"] = bool(torch.equal(c_out.int(), c_src.int()))
    (out / "debug" / "ot_stage_factorial_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    (EXP / f"{key}_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"[factorial] done {out_name} in {elapsed:.1f}s audit={audit}")
    return {"manifest": manifest, "audit": audit}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("keys", nargs="+", choices=sorted(JOBS.keys()) + ["all"])
    args = ap.parse_args()
    keys = list(JOBS.keys()) if "all" in args.keys else args.keys
    EXP.mkdir(parents=True, exist_ok=True)
    results = {}
    for k in keys:
        results[k] = _run_one(k)
    (EXP / "run_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
