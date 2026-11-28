#!/usr/bin/env python3
"""Probe: generate the concept world with per-window ENV⊕CONCEPT conds, so the
concept appearance is automatically conditioned on the local environment
(generalizes across river/wall/shelterbelt/desert/road with no per-scene knob).

For each concept (river, road) it samples, on the env coords:
  pure  : every anchor = concept sentence        (current v7/v8 extreme)
  conj  : each window cond = envOT[wi] ⊕ concept (concept IN THIS environment)
and reports per-bin decoded color alongside the environment.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


CONCEPTS = {
    "river": "A long continuous winding river seen from directly overhead, clear blue water, smooth reflective water surface, a single connected river channel with gentle curves, aerial top-down view on flat ground",
    "road":  "A long continuous paved asphalt road seen from directly overhead, flat smooth gray road surface, a single connected road path with gentle curves, aerial top-down view on flat ground",
}


def main():
    from core import _env  # noqa
    import trellis.modules.sparse as sp
    from core.k_cond_sampler import stack_conds
    from core.anchorworld.window_morph import build_window_plan
    from core.trellis_text import load_trellis_text_pipeline
    from core.topo_field import skeleton_distance_weights

    R = "outputs/anchorworld_5x5_river_seed42"
    env = torch.load(R + "/cache/world_slat.pt", weights_only=True)
    coords = env["coords"]
    planar = coords[:, 1:3].double() / 64.0
    w = torch.as_tensor(
        skeleton_distance_weights("assets/topology_maps/random_road_map_rot180.png", "black",
                                  planar.numpy(), extent=3.0, flip_y=True,
                                  half_width=3.5, shoulder=2.0))
    pipeline = load_trellis_text_pipeline()
    dev = pipeline.device
    world, all_windows = build_window_plan(5, 5, window_size=64, overlap_ratio=0.5)
    windows = all_windows
    import os as _os
    if _os.environ.get("PROBE_WINS"):
        keep = {tuple(int(v) for v in pair.split(","))
                for pair in _os.environ["PROBE_WINS"].split(";")}
        windows = [w for w in all_windows
                   if (int(w.grid_index[0]), int(w.grid_index[1])) in keep]
        print(f"[probe] subset windows: {[tuple(int(v) for v in w.grid_index) for w in windows]}")

    # SLAT-sigma env OT per window (cached).
    env_ot = [torch.load(f"{R}/cache/ot_conds_slat/win_{i}.pt", weights_only=True).to(dev)
              for i in range(len(all_windows))]

    coords_d = coords.to(dev)

    def slat_from(win_conds, label):
        dummy = [{"cond": win_conds[0], "neg_cond": win_conds[0]} for _ in range(2)]
        merged = stack_conds(dummy)
        from core.anchorworld.world_multidiffusion import sample_slat_world_multidiffusion
        out = sample_slat_world_multidiffusion(
            pipeline, merged, coords_d, windows,
            [[0.0, 0.0], [3.0, 3.0]], 1.25,
            steps=25, cfg_strength=7.5, cfg_interval=(0.5, 1.0), rescale_t=3.0,
            voxel_to_world=1 / 64, seed=43, cond_fusion="ot",
            window_ot_conds=win_conds, filament_guide=None,
        )
        assert torch.equal(out.coords, coords_d)
        return out

    def decode_color_feats(slat):
        # decoder color logits -> rgb per gaussian (32 slots); return per-voxel mean rgb
        from core.anchorworld.decode_logit_blend import _decoder_logits
        import trellis.modules.sparse as sp2
        # process in one shot on full coords is large; do per window cheaply
        # but simpler: decode whole (may be heavy) -> use window loop
        rgbs = []
        dec = pipeline.models["slat_decoder_gs"]
        SH = 0.28209479177387814
        c0, c1 = dec.layout["_features_dc"]["range"]
        for wi, win in enumerate(windows):
            from core.anchorworld.world_multidiffusion import _coords_in_window
            m = _coords_in_window(coords[:, 1:], win)
            idx = m.nonzero(as_tuple=False).flatten()
            origin = torch.tensor(win.origin, device=dev, dtype=torch.long)
            lc = torch.cat([torch.zeros((idx.numel(), 1), device=dev, dtype=torch.int32),
                            coords[idx, 1:].to(dev) - origin], 1).int()
            h = _decoder_logits(dec, sp2.SparseTensor(feats=slat.feats[idx].to(dev), coords=lc))
            ng = int(dec.rep_config["num_gaussians"])
            rgb = torch.clamp(h.feats[:, c0:c1].reshape(-1, ng, 3) * float(
                dec.rep_config["lr"]["_features_dc"]) * SH + 0.5, 0, 1).mean(dim=1)
            rgbs.append((idx, rgb))
        out = torch.zeros(coords.shape[0], 3)
        for idx, rgb in rgbs:
            out[idx] = rgb.cpu()
        return out

    env_rgb = decode_color_feats(sp.SparseTensor(feats=env["feats"], coords=coords))
    from core.anchorworld.world_multidiffusion import _coords_in_window
    covered = torch.zeros(coords.shape[0], dtype=torch.bool)
    for win in windows:
        covered |= _coords_in_window(coords[:, 1:], win)
    print(f"[probe] covered coords in subset: {int(covered.sum())}")
    bins = [("core", covered & (w > .8)), ("mid", covered & (w > .5) & (w <= .8)),
            ("edge", covered & (w > .2) & (w <= .5))]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    which = sys.argv[2] if len(sys.argv) > 2 else "both"  # pure|conj|both
    for cname, cprompt in CONCEPTS.items():
        if only and cname != only:
            continue
        cc = pipeline.get_cond([cprompt])["cond"].to(dev)
        variants = {
            "pure": [cc for _ in windows],
            "conj": [torch.cat([env_ot[w.index], cc], dim=1) for w in windows],
        }
        for vname, vconds in variants.items():
            if which != "both" and vname != which:
                continue
            print(f"=== {cname}/{vname}: sampling ...")
            slat = slat_from(vconds, vname)
            vrgb = decode_color_feats(slat)
            torch.save(vrgb, f"outputs/probe_conj_{cname}_{vname}_rgb.pt")
            torch.save({"feats": slat.feats.cpu(), "coords": slat.coords.cpu()},
                       f"outputs/probe_conj_{cname}_{vname}_slat.pt")
            print(f"{'bin':6s} | env / {vname}")
            for bn, sel in bins:
                e = env_rgb[sel].mean(0); v = vrgb[sel].mean(0)
                print(f"{bn:6s} | ({e[0]:.2f},{e[1]:.2f},{e[2]:.2f}) "
                      f"({v[0]:.2f},{v[1]:.2f},{v[2]:.2f})")
            import gc
            del slat, vrgb, vconds
            gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
