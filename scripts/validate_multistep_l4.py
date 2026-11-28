#!/usr/bin/env python3
"""Single-window multi-step LATE guidance validation.

Real rectified-flow sampling for one window (forest env cond + CFG). First half
is fully free; from t ≤ T_GUIDE every step applies a posterior gradient that
pushes occupancy into an off-center ground band (y=BAND_Y) and empties the
ground just outside it. Compare against an unguided run with the same noise.

Outputs top-down ground-occupancy images + in/outside fractions.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

R = 64
BAND_Y, BAND_HALF = 20, 3
Z_LO, Z_HI = 27, 38  # native forest content actually sits in this layer
T_GUIDE = 0.55
KAPPA = 0.25
STEPS = 25


def _masks(dev):
    gx = torch.arange(R, device=dev)[:, None, None]
    gy = torch.arange(R, device=dev)[None, :, None]
    gz = torch.arange(R, device=dev)[None, None, :]
    ground = (gz >= Z_LO) & (gz <= Z_HI) & (gx >= 0)
    band = ground & (torch.abs(gy - BAND_Y) < BAND_HALF)
    outside = ground & (torch.abs(gy - BAND_Y) >= BAND_HALF + 2)
    return band, outside


def _x0_logits(flow, decoder, z, t, cond):
    tb = torch.full((1,), 1000 * t, device=z.device)
    v = flow(z, tb, cond, 0)
    return decoder(z - t * v), v


def _run(flow, decoder, z0, cond, neg, schedule, *, guided: bool, dev):
    band, outside = _masks(dev)
    z = z0.clone()
    for step_idx, (t, t_prev) in enumerate(schedule):
        dt = t - t_prev
        # Normal CFG Euler step (no graph — only the local guidance below needs one).
        with torch.no_grad():
            tb = torch.full((1,), 1000 * t, device=dev)
            vp = flow(z, tb, cond, step_idx)
            if t <= 1.0:
                vn = flow(z, tb, neg, step_idx)
                vcfg = (1.0 + 7.5) * vp - 7.5 * vn
            else:
                vcfg = vp
            z = (z - dt * vcfg).detach()

        if guided and t <= T_GUIDE:
            zg = z.detach().requires_grad_(True)
            logits, _ = _x0_logits(flow, decoder, zg, t, cond)
            p = torch.sigmoid(logits)[0, 0]
            E = -p[band].mean() + p[outside].mean()
            g = torch.autograd.grad(E, zg)[0]
            gr = g.pow(2).mean().sqrt().clamp_min(1e-8)
            z = (z - KAPPA * (g / gr)).detach()

    # Final occupancy: at the last step z ≈ x0, decode it directly.
    with torch.no_grad():
        logits = decoder(z)
        p = torch.sigmoid(logits)[0, 0]
        occ = p > 0.5
    print(
        f"[debug {'guided' if guided else 'base'}] logits "
        f"[{float(logits.min()):.2f},{float(logits.max()):.2f}] "
        f"total occ voxels={int(occ.sum())} z[{float(z.min()):.2f},{float(z.max()):.2f}]"
    )
    return occ


def _top_image(occ):
    return occ.any(dim=2).cpu().numpy()  # collapse height → [x,y]


def main():
    from core import _env  # noqa: F401
    from core.anchorworld.world_multidiffusion import _t_schedule
    from core.trellis_text import load_trellis_text_pipeline

    pipe = load_trellis_text_pipeline()
    dev = pipe.device
    flow = pipe.models["sparse_structure_flow_model"]
    decoder = pipe.models["sparse_structure_decoder"]
    forest = (
        "A lush green forest and park landscape viewed straight down from above, "
        "dense green trees, grassy lawns, wide aerial terrain map"
    )
    cd = pipe.get_cond([forest])
    cond, neg = cd["cond"].to(dev), cd["neg_cond"][:1].to(dev)

    # Guidance backprop through the dense decoder needs the memory held by the
    # unused SLAT models; move them to CPU and free the cache before sampling.
    for name, m in pipe.models.items():
        if name not in ("sparse_structure_flow_model", "sparse_structure_decoder"):
            m.to("cpu")
    # The CLIP/text encoder used by get_cond is large; release it if exposed.
    for attr in ("text_cond_model", "cond_model", "clip_model"):
        if hasattr(pipe, attr):
            obj = getattr(pipe, attr)
            if hasattr(obj, "to"):
                obj.to("cpu")
            elif isinstance(obj, dict):
                for v in obj.values():
                    if hasattr(v, "to"):
                        v.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[mem] after offload GPU MiB: {torch.cuda.memory_allocated()/2**20:.0f}")

    reso = int(flow.resolution)
    torch.manual_seed(42)
    z0 = torch.randn(1, flow.in_channels, reso, reso, reso, device=dev)
    sched = _t_schedule(STEPS, rescale_t=3.0)

    occ_base = _run(flow, decoder, z0, cond, neg, sched, guided=False, dev=dev)
    occ_guide = _run(flow, decoder, z0, cond, neg, sched, guided=True, dev=dev)

    band, outside = _masks(dev)
    for name, occ in [("base", occ_base), ("guided", occ_guide)]:
        bi = float(occ[band].float().mean())
        oi = float(occ[outside].float().mean())
        print(f"[{name}] band occ={bi:.3f} outside occ={oi:.3f} selectivity={bi-oi:+.3f}")

    from PIL import Image, ImageDraw

    def save(occ, path):
        # Occupancy DENSITY within the content layer, mapped to grayscale.
        layer = occ[:, :, Z_LO : Z_HI + 1].float().mean(dim=2)  # [x,y] 0..1
        top = (layer.cpu().numpy().T * 255).astype(np.uint8)  # y rows, x cols
        im = Image.fromarray(top).convert("RGB")
        d = ImageDraw.Draw(im)
        yp = int(BAND_Y / R * im.height)
        d.line([(0, yp), (im.width, yp)], fill=(255, 0, 0), width=1)
        im = im.resize((500, 500), Image.NEAREST)
        im.save(path)
        print(f"saved {path}")

    out = Path("outputs/validate_multistep_l4")
    out.mkdir(parents=True, exist_ok=True)
    save(occ_base, out / "base_top.png")
    save(occ_guide, out / "guided_top.png")


if __name__ == "__main__":
    main()
