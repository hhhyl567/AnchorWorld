#!/usr/bin/env python3
"""Numeric-only probe: cross-world blend position (latent midpoint vs decoder
logits) and per-attribute policies. No rendering, no image output."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main():
    from core import _env  # noqa
    import trellis.modules.sparse as sp
    from core.anchorworld.window_morph import build_window_plan
    from core.anchorworld.world_multidiffusion import _coords_in_window
    from core.anchorworld.decode_logit_blend import _decoder_logits
    from core.trellis_text import load_trellis_text_pipeline

    gx, gy = 3, 3
    world, windows = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    win = next(w for w in windows if (int(w.grid_index[0]), int(w.grid_index[1])) == (gx, gy))
    env_d = torch.load("outputs/anchorworld_5x5_reslat_baseline_seed42/cache/world_slat.pt", weights_only=True)
    road_d = torch.load("outputs/anchorworld_5x5_roadboth_probe/cache/world_slat.pt", weights_only=True)
    wc = env_d["coords"]; assert torch.equal(wc, road_d["coords"])

    pipeline = load_trellis_text_pipeline()
    device = pipeline.device
    dec = pipeline.models["slat_decoder_gs"].to(device)

    m = _coords_in_window(wc[:, 1:], win)
    idx = m.nonzero(as_tuple=False).flatten()
    origin = torch.tensor(win.origin, device=device, dtype=torch.long)
    xyz = wc[idx, 1:].to(device)
    lc = torch.cat([torch.zeros((idx.numel(), 1), device=device, dtype=torch.int32), xyz - origin], 1).int()
    ef = env_d["feats"][idx].to(device); rf = road_d["feats"][idx].to(device)

    from core.topo_field import skeleton_distance_weights
    planar = wc[idx, 1:3].double() / 64.0
    w = torch.as_tensor(
        skeleton_distance_weights("assets/topology_maps/random_road_map_rot180.png", "black",
                                  planar.numpy(), extent=3.0, flip_y=True,
                                  half_width=3.5, shoulder=2.0),
        device=device, dtype=ef.dtype)

    def logs(feats):
        return _decoder_logits(dec, sp.SparseTensor(feats=feats, coords=lc)).feats.float()

    c0, c1 = dec.layout["_features_dc"]["range"]
    o0, o1 = dec.layout["_opacity"]["range"]

    L_env, L_road = logs(ef), logs(rf)
    L_A = logs(ef * (1 - w[:, None]) + rf * w[:, None])
    L_B = L_env * (1 - w[:, None]) + L_road * w[:, None]
    # D: blend ONLY color logits; keep env xyz/scaling/rotation/opacity.
    L_D = L_env.clone()
    L_D[:, c0:c1] = L_B[:, c0:c1]
    # E: color + opacity blend, but opacity biased to env (0.35 road share).
    L_E = L_B.clone()
    wo = 0.35 * w
    L_E[:, o0:o1] = L_env[:, o0:o1] * (1 - wo[:, None]) + L_road[:, o0:o1] * wo[:, None]

    SH = 0.28209479177387814
    lr_c = float(dec.rep_config["lr"]["_features_dc"])
    lr_o = float(dec.rep_config["lr"]["_opacity"])
    ob = float(dec.rep_config["opacity_bias"])

    def color(L):
        return torch.clamp(L[:, c0:c1].reshape(-1, 3) * lr_c * SH + 0.5, 0, 1)
    def opac(L):
        return torch.sigmoid(L[:, o0:o1].reshape(-1) * lr_o + ob)

    Cs = {"ENV": color(L_env), "ROAD": color(L_road), "A": color(L_A),
          "B": color(L_B), "D": color(L_D), "E": color(L_E)}
    Os = {"ENV": opac(L_env), "ROAD": opac(L_road), "A": opac(L_A),
          "B": opac(L_B), "D": opac(L_D), "E": opac(L_E)}

    # bin voxels by w; slots are 32 per voxel so expand w
    bins = [("core w>.8", w > .8), ("mid .5-.8", (w > .5) & (w <= .8)),
            ("edge .2-.5", (w > .2) & (w <= .5)), ("out w<.2", w <= .2)]
    print(f"{'bin':12s} {'n':6s} | " + " | ".join(f"{k:^17s}" for k in Cs))
    for name, sel in bins:
        slot_sel = sel.repeat_interleave(32)
        cells = []
        for k in Cs:
            rgb = Cs[k][slot_sel].mean(0).tolist(); op = float(Os[k][slot_sel].mean())
            cells.append(f"({rgb[0]:.2f},{rgb[1]:.2f},{rgb[2]:.2f})o{op:.2f}")
        print(f"{name:12s} {int(sel.sum()):6d} | " + " | ".join(f"{c:^17s}" for c in cells))

    # How many fully-transparent (op<.2) slots per variant inside road core:
    print("\nlow-opacity slot fraction in core (op<.2):")
    sel = (w > .8).repeat_interleave(32)
    for k in Os:
        print(f"  {k:5s} {float((Os[k][sel] < .2).float().mean()):.3f}")


if __name__ == "__main__":
    main()
