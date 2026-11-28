#!/usr/bin/env python3
"""L4 feasibility probe: gradient through the frozen sparse SS model.

Questions:
  1. Does ∇_{z_t} E exist and stay finite through flow_model + dense SS decoder?
  2. Does one guidance step move occupancy toward an OFF-center ground strip
     (intra-tile position that the text cond cannot specify)?

Single window, forest environment cond. Target band is a ground strip offset to
planar y=20 (not the centered 32), so object-centering cannot satisfy it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> None:
    from core import _env  # noqa: F401
    from core.trellis_text import load_trellis_text_pipeline

    pipe = load_trellis_text_pipeline()
    dev = pipe.device
    flow = pipe.models["sparse_structure_flow_model"]
    decoder = pipe.models["sparse_structure_decoder"]

    forest = (
        "A lush green forest and park landscape viewed straight down from above, "
        "dense green trees, grassy lawns, wide aerial terrain map"
    )
    cond = pipe.get_cond([forest])["cond"].to(dev)

    reso = int(flow.resolution)
    for t_val in (0.8, 0.4):
        torch.manual_seed(42)
        z = torch.randn(1, flow.in_channels, reso, reso, reso, device=dev)
        z = z.detach().requires_grad_(True)
        _probe_t(t_val, z, flow, decoder, cond, dev)

def _probe_t(t_val, z, flow, decoder, cond, dev):
    # Differentiable one-step clean estimate: x0 = z_t − t·v.
    t_batch = torch.full((1,), 1000 * t_val, device=dev)
    v = flow(z, t_batch, cond, 0)
    x0 = z - t_val * v
    logits = decoder(x0)  # [1,1,64,64,64]
    p = torch.sigmoid(logits)[0, 0]  # [x,y,z] dense occupancy prob

    # SS latent crop is 16³; the decoder upsamples to 64³. Target on the 64³
    # output grid: ground strip at y=20 (not centered 32), half-width 4.
    R = 64
    gx = torch.arange(R, device=dev)[:, None, None]
    gy = torch.arange(R, device=dev)[None, :, None]
    gz = torch.arange(R, device=dev)[None, None, :]
    ground = (gz < 16) & (gx >= 0)
    band = ground & (torch.abs(gy - 20) < 4)
    outside = ground & ~band

    E = -p[band].mean() + p[outside].mean()

    grad = torch.autograd.grad(E, z)[0]
    finite = bool(torch.isfinite(grad).all())
    g_rms = float(grad.pow(2).mean().sqrt())
    print(
        f"\n[probe t={t_val}] grad finite={finite} grad_rms={g_rms:.5f} "
        f"|v|rms={float(v.pow(2).mean().sqrt()):.4f}"
    )

    def occ_probs(zt):
        with torch.no_grad():
            vv = flow(zt, t_batch, cond, 0)
            pp = torch.sigmoid(decoder(zt - t_val * vv))[0, 0]
        return float(pp[band].mean()), float(pp[outside].mean())

    b0, o0 = occ_probs(z.detach())
    print(f"[probe t={t_val}] baseline band={b0:.4f} out={o0:.4f}")
    g_unit = grad / g_rms
    for kappa in (0.1, 0.3, 0.6):
        b, o = occ_probs((z.detach() - kappa * g_unit).detach())
        print(
            f"[probe t={t_val}] κ={kappa:.1f} band Δ{b-b0:+.4f} out Δ{o-o0:+.4f} "
            f"selectivity {(b-o)-(b0-o0):+.4f}"
        )


if __name__ == "__main__":
    main()
