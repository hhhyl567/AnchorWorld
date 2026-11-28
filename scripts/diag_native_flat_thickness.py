"""Native single-window slab thickness for each flat-aerial prompt.

For each prompt x seed, run stock TRELLIS SS (no AnchorWorld) and measure the
planar-column vertical span distribution. A reliable ground-sheet prompt gives
mostly thin columns; a prompt still read as an object/dome gives thick columns.
This isolates prompt-engineering quality from any tiling/fusion effect.
"""
from __future__ import annotations

import numpy as np
import torch

from core import _env  # noqa: F401
from core.trellis_text import load_trellis_text_pipeline
from trellis.pipelines.samplers import FlowEulerSampler

torch.set_grad_enabled(False)

PROMPTS = {
    aid: [l.strip() for l in open(f"assets/anchor/prompts/{aid}.txt")
          if l.strip() and not l.startswith("#")][0]
    for aid in ["desert_flat", "valley_flat", "forest_flat", "snow_flat", "volcano_flat"]
}


def infer(s, m, z, t, c, i):
    return FlowEulerSampler._inference_model(s, m, z, t, c, i)


def tp(steps=25, rt=3.0):
    t = np.linspace(1, 0, steps + 1)
    t = rt * t / (1 + (rt - 1) * t)
    return [(float(t[i]), float(t[i + 1])) for i in range(steps)]


def main():
    pipe = load_trellis_text_pipeline()
    fm, dec, sss = (pipe.models["sparse_structure_flow_model"],
                    pipe.models["sparse_structure_decoder"], pipe.sparse_structure_sampler)
    dev = pipe.device
    reso, C = int(fm.resolution), int(fm.in_channels)
    g = torch.Generator(device="cpu")
    for aid, prompt in PROMPTS.items():
        c0 = pipe.get_cond([prompt]); cond, neg = c0["cond"].to(dev), c0["neg_cond"].to(dev)[:1]
        for seed in (314, 42):
            g.manual_seed(seed)
            z = torch.randn(1, C, reso, reso, reso, generator=g, device="cpu").to(dev)
            for i, (t, tpv) in enumerate(tp()):
                v = infer(sss, fm, z, t, cond, i)
                if 0.5 <= t <= 0.95:
                    vn = infer(sss, fm, z, t, neg, i)
                    v = (1 + 7.5) * v - 7.5 * vn
                z = z - (t - tpv) * v
            xyz = torch.argwhere(dec(z) > 0)[:, [0, 2, 3, 4]][:, 1:].cpu().numpy()
            x, y, zz = xyz[:, 0], xyz[:, 1], xyz[:, 2]
            key = x.astype(np.int64) * 1000 + zz
            order = np.argsort(key); ks, ys = key[order], y[order]
            _, st = np.unique(ks, return_index=True)
            spans = []
            for j, s0 in enumerate(st):
                e = st[j + 1] if j + 1 < len(st) else len(ks)
                u = np.unique(ys[s0:e]); spans.append(u.max() - u.min())
            spans = np.asarray(spans)
            print(f"{aid:13s} seed{seed:4d} N={len(y):6d} ymed={np.median(y):3.0f} "
                  f"thin<16={(spans<16).mean()*100:3.0f}% thick>40={(spans>40).mean()*100:3.0f}%")


if __name__ == "__main__":
    main()
