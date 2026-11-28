"""Attribute the sparse/off-center corner tiles in the 6x6 world run.

The world SS latent noise is deterministic: torch.manual_seed(42);
randn(1, C, 56, 16, 56). Extract each corner's 16^3 SS noise crop and run it
STANDALONE with that corner's pure prompt (native loop + native 16^3 decode).

Compare standalone-crop occupancy vs the actual multidiff world occupancy in
the matching corner tile. If the standalone crop is already sparse/off-center
it is the noise realization; if standalone is centered but world is not, the
shared-world Multidiffusion or global conv decoder is responsible.
"""
from __future__ import annotations

import numpy as np
import torch

from core import _env  # noqa: F401
from core.trellis_text import load_trellis_text_pipeline
from trellis.pipelines.samplers import FlowEulerSampler
from scripts.diag_single_window import PROMPTS

torch.set_grad_enabled(False)


def infer(s, m, z, t, cond, i):
    return FlowEulerSampler._inference_model(s, m, z, t, cond, i)


def t_pairs(steps=25, rt=3.0):
    t = np.linspace(1, 0, steps + 1)
    t = rt * t / (1 + (rt - 1) * t)
    return [(float(t[i]), float(t[i + 1])) for i in range(steps)]


def ystats(xyz):
    y = xyz[:, 1].cpu().numpy()
    if len(y) == 0:
        return "N=0"
    return f"N={len(y):6d} ymed={np.median(y):4.0f} ymean={y.mean():4.1f} y[p10,p90]=[{np.percentile(y,10):3.0f},{np.percentile(y,90):3.0f}]"


def main():
    pipe = load_trellis_text_pipeline()
    model, decoder, sampler = (
        pipe.models["sparse_structure_flow_model"],
        pipe.models["sparse_structure_decoder"],
        pipe.sparse_structure_sampler,
    )
    device = pipe.device
    reso, C = int(model.resolution), int(model.in_channels)  # 16, C
    pairs = t_pairs()

    # Reproduce world SS noise: world_ss = (224/4, 64/4, 224/4) = (56,16,56)
    torch.manual_seed(42)
    world_noise = torch.randn(1, C, 56, 16, 56, device=device)

    corners = {  # label: (SS slice origin x, SS origin z, world tile vox origin, prompt)
        "forest(0,0)": (0, 0, 0, 0, "forest"),
        "desert(5,0)": (40, 0, 160, 0, "desert"),
        "snow(0,5)": (0, 40, 0, 160, "snow"),
        "volcano(5,5)": (40, 40, 160, 160, "volcano"),
    }

    # actual multidiff world coords
    wc = torch.load(
        "outputs/anchorworld_6x6_four_corners_text3d_tile64_blend/cache/world_coords.pt",
        weights_only=True,
    )[:, 1:]

    for label, (sx, sz, wx0, wz0, key) in corners.items():
        cond0 = pipe.get_cond([PROMPTS[key]])
        cond, neg = cond0["cond"].to(device), cond0["neg_cond"].to(device)[:1]
        crop = world_noise[:, :, sx:sx + reso, :, sz:sz + reso].contiguous()
        z = crop
        for i, (t, tp) in enumerate(pairs):
            v = infer(sampler, model, z, t, cond, i)
            if 0.5 <= t <= 1.0:  # our configs use [0.5,1.0]
                vn = infer(sampler, model, z, t, neg, i)
                v = (1 + 7.5) * v - 7.5 * vn
            z = z - (t - tp) * v
        vox = decoder(z) > 0
        cc = torch.argwhere(vox)[:, [0, 2, 3, 4]].int()[:, 1:]
        print(f"{label:14s} standalone-crop({key}): {ystats(cc)}")
        # actual world occupancy inside the anchor window bbox (grid0->[0,64), grid5->[160,224))
        m = (wc[:, 0] >= wx0) & (wc[:, 0] < wx0 + 64) & (wc[:, 2] >= wz0) & (wc[:, 2] < wz0 + 64)
        print(f"{'':14s} actual-world tile      : {ystats(wc[m])}")


if __name__ == "__main__":
    main()
