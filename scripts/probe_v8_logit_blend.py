#!/usr/bin/env python3
"""Single-window probe: cross-world blend in DECODER-LOGIT space (v8).

Compares, on one forest road window, three ways of combining env vs road:

  A latent    : decode_logits(env*(1-w) + road*w)        <- current v7c
  B logit     : (1-w)*decode_logits(env) + w*decode_logits(road)
  C logit+supp: B, with opacity logits of ABOVE-ground band slots pushed down

Per voxel there are 32 fixed Gaussian slots; pre-tanh logits are 448-d
(xyz/color/scaling/rotation/opacity). Blending B happens before every
nonlinearity but AFTER the decoder network, so the road's dark-asphalt /
high-opacity commitment is preserved (unlike the latent midpoint).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/probe_v8")
    ap.add_argument("--grid", default="3,2", help="window grid_index x,y to probe")
    ap.add_argument("--ground_thr", type=float, default=6.0,
                    help="voxels above local ground counted as elevated")
    ap.add_argument("--supp_delta", type=float, default=4.0,
                    help="how far to push elevated-band opacity logits down")
    ap.add_argument("--hw", type=float, default=3.5)
    ap.add_argument("--shoulder", type=float, default=2.0)
    args = ap.parse_args()

    from core import _env  # noqa: F401  # injects Code_base sys.path for trellis
    import trellis.modules.sparse as sp
    from core.anchorworld.window_morph import build_window_plan
    from core.anchorworld.world_multidiffusion import _coords_in_window
    from core.anchorworld.decode_logit_blend import _decoder_logits
    from core.trellis_text import load_trellis_text_pipeline

    gx, gy = (int(v) for v in args.grid.split(","))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Window layout identical to the 5x5 production config.
    world, windows = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    win = next(w for w in windows if (int(w.grid_index[0]), int(w.grid_index[1])) == (gx, gy))

    env_d = torch.load("outputs/anchorworld_5x5_reslat_baseline_seed42/cache/world_slat.pt",
                       weights_only=True)
    road_d = torch.load("outputs/anchorworld_5x5_roadboth_probe/cache/world_slat.pt",
                        weights_only=True)
    wcoords = env_d["coords"]
    assert torch.equal(wcoords, road_d["coords"])

    print("[probe] loading pipeline ...")
    pipeline = load_trellis_text_pipeline()
    device = pipeline.device
    dec = pipeline.models["slat_decoder_gs"].to(device)

    mask = _coords_in_window(wcoords[:, 1:], win)
    idx = mask.nonzero(as_tuple=False).flatten()
    world_xyz = wcoords[idx, 1:]
    origin = torch.tensor(win.origin, device=device, dtype=torch.long)
    local_xyz = world_xyz.to(device) - origin
    local_coords = torch.cat(
        [torch.zeros((idx.numel(), 1), device=device, dtype=torch.int32), local_xyz.int()],
        dim=1,
    )
    env_feats = env_d["feats"][idx].to(device)
    road_feats = road_d["feats"][idx].to(device)

    # Per-point skeleton-distance weight.
    from core.topo_field import skeleton_distance_weights
    planar = wcoords[idx, 1:3].double() / 64.0
    w = skeleton_distance_weights(
        "assets/topology_maps/random_road_map_rot180.png", "black", planar.numpy(),
        extent=3.0, flip_y=True, half_width=args.hw, shoulder=args.shoulder,
    )
    w = torch.as_tensor(w, device=device, dtype=env_feats.dtype)
    print(f"[probe] window {(gx,gy)} pts={idx.numel()} w mean={float(w.mean()):.3f} "
          f"w>.5={int((w>.5).sum())}")

    # Ground z per planar column from THIS window's occupancy (low percentile).
    ground = {}
    for p in torch.unique(world_xyz[:, :2], dim=0):
        sel = (world_xyz[:, 0] == p[0]) & (world_xyz[:, 1] == p[1])
        ground[(int(p[0]), int(p[1]))] = float(np.percentile(world_xyz[sel, 2].numpy(), 12))
    gz = torch.tensor(
        [ground[(int(a), int(b))] for a, b in world_xyz[:, :2]], device=device
    )
    elevated = (world_xyz[:, 2].to(device) > gz + args.ground_thr)
    print(f"[probe] elevated any={int(elevated.sum())} "
          f"elevated&band={int((elevated & (w > 0.35)).sum())}")

    def _local(feats):
        return sp.SparseTensor(feats=feats, coords=local_coords)

    # A: latent midpoint → logits.
    blend_latent = env_feats * (1 - w[:, None]) + road_feats * w[:, None]
    logits_A = _decoder_logits(dec, _local(blend_latent)).feats.float()
    # B: logit-space blend.
    logits_env = _decoder_logits(dec, _local(env_feats)).feats.float()
    logits_road = _decoder_logits(dec, _local(road_feats)).feats.float()
    logits_B = logits_env * (1 - w[:, None]) + logits_road * w[:, None]
    # C: B + suppress elevated opacity slots inside the band.
    op0, op1 = dec.layout["_opacity"]["range"]
    logits_C = logits_B.clone()
    supp = elevated & (w > 0.35)
    logits_C[supp, op0:op1] -= args.supp_delta
    print(f"[probe] elevated band slots suppressed: {int(supp.sum())}/{supp.numel()}")

    variants = {"A_latent": logits_A, "B_logit": logits_B, "C_logit_supp": logits_C}

    # Numeric report on near-core, GROUND-level slots: decoded color & opacity.
    SH_C0 = 0.28209479177387814
    band_ground = (w > 0.6) & ~elevated
    c0, c1 = dec.layout["_features_dc"]["range"]
    rows = []
    lr_col = float(dec.rep_config["lr"]["_features_dc"])
    lr_op = float(dec.rep_config["lr"]["_opacity"])
    for name, lg in variants.items():
        dc = lg[band_ground, c0:c1].reshape(-1, 1, 3) * lr_col
        col = torch.clamp(dc * SH_C0 + 0.5, 0.0, 1.0).mean(dim=(0, 1))
        op = torch.sigmoid(lg[band_ground, op0:op1].reshape(-1) * lr_op).mean()
        rows.append((name, float(col[0]), float(col[1]), float(col[2]), float(op)))
    print(f"{'variant':14s} {'R':>6s} {'G':>6s} {'B':>6s} {'opacity':>7s}  (band ground slots)")
    for r in rows:
        print(f"{r[0]:14s} {r[1]:6.3f} {r[2]:6.3f} {r[3]:6.3f} {r[4]:7.3f}")

    # Emit + render each variant.
    from scripts.render_tile_previews import load_ply_gs, make_camera, render_gs
    for name, lg in variants.items():
        fused = sp.SparseTensor(feats=lg, coords=local_coords)
        g = dec.to_representation(fused)[0]
        ply_p = out_dir / f"{name}.ply"
        g.save_ply(str(ply_p))
        gs = load_ply_gs(str(ply_p))
        xyz_np = gs["xyz"].cpu().numpy()
        lo, hi = xyz_np.min(0), xyz_np.max(0)
        c = 0.5 * (lo + hi)
        rng = hi - lo
        span = float(rng.max())
        va = int(np.argmin(rng))          # vertical axis (smallest range)
        pa = [a for a in range(3) if a != va]
        e = np.eye(3)
        # PLY vertical axis may point down; aim the "top" eye toward +world up
        # by choosing the side from which the ground reads correctly — both
        # variants share identical geometry, so framing is directly comparable.
        cams = {
            "top": make_camera(c + e[va] * span * 1.1, c, e[pa[0]],
                               600, 600, fov_y_deg=35.0),
            "oblique": make_camera(
                c + (e[pa[0]] + e[pa[1]]) * span * 0.5 + e[va] * span * 0.7,
                c, e[va], 600, 600, fov_y_deg=35.0),
        }
        for vn, cam in cams.items():
            img = render_gs(gs, cam)
            Image_save(img, out_dir / f"{name}_{vn}.png")
        print(f"[probe] {name}: rendered")

    print(f"[probe] done → {out_dir}")


def Image_save(img, path):
    from PIL import Image
    Image.fromarray(img).save(path)


if __name__ == "__main__":
    _main()
