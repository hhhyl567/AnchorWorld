#!/usr/bin/env python
"""Phase A: city–desert transition crop, blend vs 1-point OT vs 3^3 local OT."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from core import _env  # noqa: F401
from core.anchor_encoder import encode_text_anchors_to_cache
from core.anchorworld.anchor_weights import planar_anchor_weight_field
from core.anchorworld.window_grid import build_overlapping_windows
from core.anchorworld.window_morph import anchors_to_planar_world
from core.anchorworld.world_multidiffusion import _infer_v, _ss_scale, _window_ss_slices
from core.k_cond_sampler import stack_conds
from core.local_velocity_ot import local_velocity_ot_fuse
from core.trellis_text import load_trellis_text_pipeline

ROOT = Path("/root/gpufree-data/StyleMorphWorld")
OUT = ROOT / "outputs" / "bary4_experiment" / "local_vel_ot_phase_a.json"
CFG = ROOT / "configs" / "anchorworld_5x5_four_corners_daycity_blend_noonehot.json"


def main() -> None:
    import json as _json

    cfg = _json.loads(CFG.read_text())
    pipeline = load_trellis_text_pipeline()
    device = pipeline.device
    anchors = cfg["anchors"]
    cache_dir = ROOT / "outputs" / "bary4_experiment" / "local_vel_ot_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    caches = encode_text_anchors_to_cache(
        pipeline,
        [{"id": a["id"], "prompt": a["prompt"], "label": a.get("label", a["id"])} for a in anchors],
        str(cache_dir),
    )
    pos = {a["id"]: tuple(a["position"]) for a in anchors}
    ids, planar = anchors_to_planar_world(pos)
    merged = stack_conds([caches[i]["cond"] for i in ids])
    cond = merged["cond"].to(device)
    world = (192, 192, 64)
    windows = build_overlapping_windows(world, window_size=64, overlap_ratio=0.5)
    win = next(w for w in windows if tuple(w.grid_index[:2]) == (2, 0))
    scale = _ss_scale(win.size, int(pipeline.models["sparse_structure_flow_model"].resolution))
    sl = _window_ss_slices(win, scale)
    flow = pipeline.models["sparse_structure_flow_model"]
    sampler = pipeline.sparse_structure_sampler
    ss_reso = int(flow.resolution)
    torch.manual_seed(2025)
    ch = int(getattr(flow, "in_channels", None) or getattr(flow, "channels", 8))
    crop = torch.randn(1, ch, ss_reso, ss_reso, ss_reso, device=device)
    t = 1.0
    t0 = time.time()
    vels = []
    with torch.no_grad():
        for k in range(cond.shape[0]):
            vels.append(_infer_v(sampler, flow, crop, t, cond[k : k + 1], 0)[0])
    infer_s = time.time() - t0
    grid = np.stack(
        np.meshgrid(
            np.arange(ss_reso, dtype=np.float64),
            np.arange(ss_reso, dtype=np.float64),
            np.arange(ss_reso, dtype=np.float64),
            indexing="ij",
        ),
        axis=-1,
    )
    origin = np.asarray(win.origin, dtype=np.float64)
    world_xyz = origin + (grid + 0.5) * float(scale)
    pts = np.stack([world_xyz[..., 0], world_xyz[..., 1]], axis=-1)
    w_np = planar_anchor_weight_field(pts, planar, sigma=80.0)
    w = torch.as_tensor(w_np, device=device, dtype=vels[0].dtype)
    mem0 = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0

    a2, st2 = local_velocity_ot_fuse(vels, w, radius=0)
    t1 = time.time()
    a1, st1 = local_velocity_ot_fuse(vels, w, radius=1, sigma_x=1.0, max_iter=6)
    ot_s = time.time() - t1
    t2 = time.time()
    a1b, st1b = local_velocity_ot_fuse(vels, w, radius=1, sigma_x=2.0, max_iter=6)
    ot_s2 = time.time() - t2
    a0 = a2
    a2_err = float((a2 - a0).square().mean().sqrt().item())
    report = {
        "window_grid": list(win.grid_index),
        "window_origin": list(win.origin),
        "ss_reso": ss_reso,
        "infer_s": infer_s,
        "ot_s_sigma1": ot_s,
        "ot_s_sigma2": ot_s2,
        "peak_mem_mib": mem0,
        "A2_minus_A0_rms": a2_err,
        "A1_sigma_x_1": st1,
        "A1_sigma_x_2": st1b,
        "A2": st2,
        "A1_minus_A0_rms_sigma1": float((a1 - a0).square().mean().sqrt().item()),
        "A1_minus_A0_rms_sigma2": float((a1b - a0).square().mean().sqrt().item()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
