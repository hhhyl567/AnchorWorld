"""diag_global_decode.py — decode the ENTIRE world SLAT in one decoder pass.

The normal AnchorWorld path decodes one 64³ crop per window: the same shared
SLAT voxel is decoded repeatedly with different sparse-attention context, and
adjacent crops produce offset (~0.01–0.03 tile) surfaces at their Voronoi
seam.  This diagnostic samples the shared world SLAT exactly as usual, then
runs ``slat_decoder_gs`` ONCE on all occupied voxels with their world coords
(192³ for 5×5).  No stitching, no duplicates: if the regular seam bands
disappear, corrugation is a per-crop decode artifact; if they remain, it is in
the shared SLAT field itself.

Output coordinates: decoder maps (coord+0.5)/64-0.5, so world gaussians land
in [-0.5, (G-1)*s+0.5]; save_ply then applies (x,y,z)->(x,-z,y), and we apply
the same flip_y sign as the tiled exporters.

Usage:
    python scripts/diag_global_decode.py --src outputs/diag_diagonal_overlap_coverage \
        --out outputs/diag_diagonal_global_decode
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from core import _env  # noqa: F401


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="run with cache/world_coords.pt + config.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = _ROOT / src
    out = Path(args.out)
    if not out.is_absolute():
        out = _ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    with open(src / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    aw = cfg.get("anchorworld") or {}
    morph_cfg = dict(cfg.get("morphing") or {})

    window_size = int(aw.get("window_size", 64))
    overlap_ratio = float(aw.get("overlap_ratio", 0.5))
    sigma = float(aw.get("sigma", 48.0))
    tile_span = float(aw.get("tile_span", 1.0))
    voxel_to_world = float(aw.get("voxel_to_world", tile_span / window_size))
    sigma_planar = sigma * voxel_to_world
    run_seed = int(morph_cfg.get("seed", 42))
    flip_y = bool(aw.get("flip_y", True))

    from pipeline import build_anchorworld as baw
    from core.anchorworld.window_morph import (
        anchors_to_planar_world,
        build_window_plan,
    )
    from core.anchorworld.world_multidiffusion import sample_slat_world_multidiffusion
    from core.trellis_text import load_trellis_text_pipeline
    from core.anchor_encoder import encode_text_anchors_to_cache

    W, H = int(cfg["grid"]["w"]), int(cfg["grid"]["h"])
    world, windows = build_window_plan(W, H, window_size=window_size, overlap_ratio=overlap_ratio)

    anchor_entries = baw._resolve_text_anchors(cfg, str(src))
    anchor_positions = {a["id"]: tuple(a["position"]) for a in anchor_entries}
    anchor_ids, planar = anchors_to_planar_world(
        anchor_positions,
        window_size=window_size,
        overlap_ratio=overlap_ratio,
        voxel_to_world=voxel_to_world,
    )

    print("[global-decode] loading pipeline ...")
    pipeline = load_trellis_text_pipeline()
    print("[global-decode] refreshing anchor caches from src ...")
    anchor_caches = encode_text_anchors_to_cache(
        pipeline=pipeline,
        anchor_configs=anchor_entries,
        cache_dir=str(src / "cache"),
        seed=run_seed,
        run_solo=False,
        solo_sampler_params={},
    )

    # --- assemble merged cond + OT conds (same plumbing as run_strict_anchorworld) ---
    device = pipeline.device
    cond_dicts = [
        {"cond": anchor_caches[aid]["cond"]["cond"].to(device),
         "neg_cond": anchor_caches[aid]["cond"]["neg_cond"].to(device)}
        for aid in anchor_ids
    ]
    from core.k_cond_sampler import stack_conds

    merged = stack_conds(cond_dicts)
    cond_fusion = str(morph_cfg.get("cond_fusion", "blend")).lower()
    window_ot_conds = None
    if cond_fusion == "ot":
        from core.ot_cond_fusion import precompute_window_ot_conds

        window_ot_conds = precompute_window_ot_conds(
            merged["cond"],
            windows,
            planar,
            sigma_planar,
            voxel_to_world=voxel_to_world,
            one_hot_at_anchors=bool(morph_cfg.get("one_hot_at_anchors", False)),
            anchor_ids=anchor_ids,
            anchor_grid_positions=anchor_positions,
            ot_kwargs={
                "max_iter": int(morph_cfg.get("ot_max_iter", 20)),
                "method": str(morph_cfg.get("ot_method", "auto")),
                "sinkhorn_epsilon": float(morph_cfg.get("ot_sinkhorn_epsilon", 0.05)),
            },
        )

    coords = torch.load(src / "cache" / "world_coords.pt", map_location="cpu", weights_only=True)
    coords = coords.to(device).int()
    print(f"[global-decode] world={world} occupied N={coords.shape[0]}")

    print("[global-decode] sampling shared world SLAT ...")
    t0 = time.perf_counter()
    slat = sample_slat_world_multidiffusion(
        pipeline,
        merged,
        coords,
        windows,
        planar,
        sigma_planar,
        steps=int(morph_cfg.get("slat_steps", 25)),
        cfg_strength=float(morph_cfg.get("cfg_strength", 3.5)),
        cfg_interval=tuple(morph_cfg.get("cfg_interval", (0.5, 1.0))),
        rescale_t=float(morph_cfg.get("rescale_t", 3.0)),
        voxel_to_world=voxel_to_world,
        seed=run_seed + 1,
        one_hot_at_anchors=bool(morph_cfg.get("one_hot_at_anchors", False)),
        anchor_ids=anchor_ids,
        anchor_grid_positions=anchor_positions,
        cond_fusion=cond_fusion,
        window_ot_conds=window_ot_conds,
        window_update="jacobi",
    )
    print(f"[global-decode] SLAT done in {time.perf_counter()-t0:.1f}s")
    (out / "cache").mkdir(parents=True, exist_ok=True)
    torch.save(
        {"feats": slat.feats.detach().cpu(), "coords": slat.coords.detach().cpu()},
        out / "cache" / "world_slat.pt",
    )

    # --- ONE decoder pass over the whole world (coords already in world frame) ---
    # Offload every model except the GS decoder: the full 5×5 sparse crop is
    # the only thing that needs the memory here.
    print("[global-decode] offloading other models to CPU ...")
    dec = pipeline.models["slat_decoder_gs"]
    for name, m in list(pipeline.models.items()):
        if m is not dec:
            m.cpu()
    for name, m in getattr(pipeline, "text_cond_model", {}).items():
        try:
            m.cpu()
        except AttributeError:
            pass
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[global-decode] after offload: allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB "
        f"reserved={torch.cuda.memory_reserved()/2**30:.2f} GiB; decoder params "
        f"{sum(p.numel() for p in dec.parameters())/1e6:.0f}M",
        flush=True,
    )
    print("[global-decode] single global slat_decoder_gs pass (probed) ...")
    t0 = time.perf_counter()

    def mem(tag):
        torch.cuda.synchronize()
        print(
            f"  [mem] {tag:24s} alloc={torch.cuda.memory_allocated()/2**30:6.2f} GiB "
            f"resv={torch.cuda.memory_reserved()/2**30:6.2f} GiB",
            flush=True,
        )

    # Manual forward mirroring SparseTransformerBase.forward with probes.
    dec = pipeline.models["slat_decoder_gs"]
    x = slat
    with torch.no_grad():
        h = dec.input_layer(x)
        mem("input_layer")
        h = h + dec.pos_embedder(x.coords[:, 1:])
        h = h.type(dec.dtype)
        mem("pos+cast")
        for bi, block in enumerate(dec.blocks):
            try:
                h = block(h)
            except torch.cuda.OutOfMemoryError:
                print(f"  [mem] OOM at block {bi}")
                raise
            if bi % 2 == 0 or bi == len(dec.blocks) - 1:
                mem(f"block {bi} ({block.attn.attn_mode})")
        h = h.type(x.dtype)
        import torch.nn.functional as F

        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        mem("blocks done")
        h = dec.out_layer(h)
        mem("out_layer")
        gaussians = dec.to_representation(h)
    mem("to_representation")
    g = gaussians[0]
    print(f"[global-decode] decoded {g.get_xyz.shape[0]} gaussians in {time.perf_counter()-t0:.1f}s")

    ply_path = str(out / "gaussians_scene.ply")
    g.save_ply(ply_path)  # applies model->PLY transform (x,-z,y)

    # apply the same flip_y sign as tiled exporters (model y -> PLY z sign flip)
    from plyfile import PlyData
    from core.anchorworld.overlap_blend import _save_ply_vertices

    ply = PlyData.read(ply_path)
    v = np.array(ply["vertex"].data.copy())
    if flip_y:
        # tiled exporters flip the PLY vertical axis (PLY y = model z)
        v["y"] = -v["y"]
    _save_ply_vertices(ply_path, v)

    stride = tile_span * (1.0 - overlap_ratio)
    with open(out / "gaussians_scene_meta.json", "w") as f:
        json.dump(
            {
                "mode": "diag_global_single_decode",
                "num_gaussians": int(v.shape[0]),
                "stride": stride,
                "tile_span": tile_span,
                "flip_y": flip_y,
                "cond_fusion": cond_fusion,
                "src": str(src),
            },
            f,
            indent=2,
        )
    import shutil

    shutil.copy2(src / "config.json", out / "config.json")

    from core.slat_utils import ply_to_splat

    ply_to_splat(ply_path, str(out / "gaussians_scene.splat"))
    from scripts.render_tile_previews import render_ply

    render_ply(
        ply_path,
        str(out / "previews"),
        res=800,
        views="top,high,oblique,oblique2,low,side,side_neg,front,back",
        world_y_up=True,
    )
    print("[global-decode] done →", out)


if __name__ == "__main__":
    main()
