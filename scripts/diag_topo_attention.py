"""Diagnose how much cross-attention actually uses the topology (vision) tokens.

Zero-training topology fuses CLIP-vision tokens with CLIP-text tokens in the text
TRELLIS cross-attn.  The text flow models never saw image tokens during training,
so this checks whether the 256 vision keys receive any real attention mass.

For chosen windows we rebuild the exact fused context used in sampling, attach
read-only hooks to every SS cross-attn block, recompute the softmax over the
[77 text ; 256 vision] keys from the real q/k, and report:

    vision_mass = total attention weight landing on vision keys  (uniform = 0.769)

Run: python scripts/diag_topo_attention.py
"""

from __future__ import annotations

import types

import numpy as np
import torch

from core.anchor_encoder import encode_text_anchors_to_cache
from core.anchorworld import build_window_plan
from core.anchorworld.window_morph import anchors_to_planar_world
from core.k_cond_sampler import stack_conds
from core.ot_cond_fusion import precompute_window_ot_conds
from core.topology_cond import encode_window_topo_conds
from core.anchorworld.world_multidiffusion import TopoContextInjector, _infer_v


def main():
    from core.trellis_text import load_trellis_text_pipeline

    device = "cuda"
    cfg_path = "configs/anchorworld_5x5_diagonal_daycity_forest_topo_roadmap.json"
    import json, os, tempfile

    cfg = json.load(open(cfg_path))
    W, H = cfg["grid"]["w"], cfg["grid"]["h"]
    aw = cfg["anchorworld"]
    wsize = int(aw.get("window_size", 64)); ov = float(aw.get("overlap_ratio", 0.5))
    world, windows = build_window_plan(W, H, window_size=wsize, overlap_ratio=ov)
    v2w = float(aw.get("voxel_to_world", 1.0 / wsize))

    pipe = load_trellis_text_pipeline()
    caches = encode_text_anchors_to_cache(pipe, cfg["anchors"], tempfile.mkdtemp())
    ids = [a["id"] for a in cfg["anchors"]]
    pos = {a["id"]: tuple(a["position"]) for a in cfg["anchors"]}
    _, planar = anchors_to_planar_world(pos, window_size=wsize, overlap_ratio=ov, voxel_to_world=v2w)
    merged = stack_conds([{"cond": caches[i]["cond"]["cond"].to(device),
                           "neg_cond": caches[i]["cond"]["neg_cond"].to(device)} for i in ids])
    sigma_planar = float(aw["sigma"]) * v2w
    ot = precompute_window_ot_conds(
        merged["cond"], windows, planar, sigma_planar, voxel_to_world=v2w,
        one_hot_at_anchors=True, anchor_ids=ids, anchor_grid_positions=pos,
        ot_kwargs={"max_iter": 20, "method": "hungarian", "sinkhorn_epsilon": 0.05},
    )
    tmp = tempfile.mkdtemp()
    topo = encode_window_topo_conds(pipe, windows, world, cfg["topology"], tmp)
    inj = TopoContextInjector(topo, "concat", 1.0)

    flow = pipe.models["sparse_structure_flow_model"]
    blocks = flow.blocks
    n_text = int(ot[0].shape[1])  # 77
    Hd = 16
    records: dict[int, dict] = {}

    def make_hooks(bi):
        box = {}

        def pre(mod, args, kwargs):
            box["x"] = kwargs["x"]
            box["context"] = kwargs["context"]

        def post(mod, inp, out):
            x, context = box["x"], box["context"]
            with torch.no_grad():
                context = context.type(mod.to_kv.weight.dtype)
                x = x.type(mod.to_q.weight.dtype)
                B, L, _ = x.shape
                T = context.shape[1]
                q = mod.to_q(x).reshape(B, L, Hd, -1).permute(0, 2, 1, 3).float()
                kv = mod.to_kv(context).reshape(B, T, 2, Hd, -1).permute(2, 0, 3, 1, 4).float()
                k = kv[0]
                ktext, kvis = k[..., :n_text, :], k[..., n_text:, :]
                scale = q.shape[-1] ** -0.5
                logits = (q @ k.transpose(-1, -2)) * scale
                # clip fp16-extreme logits before exp (flash attn does fp32 online
                # softmax; we only need a robust attention-mass estimate)
                logits = logits.nan_to_num(nan=0.0).clamp(-30.0, 30.0)
                if bi == 0:
                    print(f"[blk0 nancheck] q {torch.isnan(q).any().item()} k {torch.isnan(k).any().item()} "
                          f"logits nan {torch.isnan(logits).any().item()} inf {torch.isinf(logits).any().item()} "
                          f"qabsmax {q.abs().max().item():.1f}")
                m = logits.max(-1, keepdim=True).values
                e = torch.exp(logits - m); probs = e / e.sum(-1, keepdim=True)
                vmass = float(probs[..., n_text:].sum(-1).nan_to_num().mean())
                kn_text = ktext.float().norm(dim=-1).mean().item()
                kn_vis = kvis.float().norm(dim=-1).mean().item()
                lo_vis = logits[..., n_text:]
                if bi == 0 or bi == 11 or bi == 23:
                    print(f"[blk{bi}] keyL2 text {kn_text:.2f} vis {kn_vis:.2f} ratio {kn_vis/max(kn_text,1e-9):.2f} "
                          f"vis-logit mean {lo_vis.mean().item():.2f} text-logit mean {logits[...,:n_text].mean().item():.2f}")
                records[bi] = {
                    "vmass": vmass,
                    "kn_ratio": kn_vis / max(kn_text, 1e-9),
                }
        return (b_mod.cross_attn.register_forward_pre_hook(pre, with_kwargs=True),
                b_mod.cross_attn.register_forward_hook(post))

    hs = []
    for i, b_mod in enumerate(blocks):
        hs.extend(make_hooks(i))

    reso = int(flow.resolution)
    for wi in (0, 12):
        records.clear()
        ctx = inj.context(wi, ot[wi])
        z = torch.randn(1, flow.in_channels, reso, reso, reso, device=device)
        _infer_v(pipe.sparse_structure_sampler, flow, z, 0.8, ctx, 0)
        nblk = len(records)
        vm = [records[i]["vmass"] for i in sorted(records)]
        kr = [records[i]["kn_ratio"] for i in sorted(records)]
        print(f"\n=== window {wi} ({'anchor city' if wi==0 else 'center blend'}) keys={ctx.shape[1]} ===")
        print(f"{'block':>5} {'vis_mass':>9} {'keyL2 vis/text':>14}")
        for j, bi in enumerate(sorted(records)):
            if bi < 4 or bi % 4 == 0 or bi == nblk - 1:
                print(f"{bi:>5} {vm[j]:>9.4f} {kr[j]:>14.2f}")
        print(f"vision attention mass: mean={np.mean(vm):.4f}  "
              f"early(0-3)={np.mean(vm[:4]):.4f}  mid={np.mean(vm[8:16]):.4f}  late(20-23)={np.mean(vm[20:24]):.4f}")
        print(f"(uniform-key baseline = 256/333 = {256/333:.3f}; near 0 = vision tokens ignored)")
    for h in hs:
        h.remove()


if __name__ == "__main__":
    main()
