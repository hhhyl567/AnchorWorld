#!/usr/bin/env python3
"""Probe: which gradient paths through the frozen SLAT stack actually connect?

Answers three yes/no questions on one local 64^3 window of clean coords:

1. SLAT flow output feats are differentiable w.r.t. input feats;
2. Gaussian-decoder outputs (xyz / opacity) are differentiable w.r.t. feats;
3. (reported only if 2 holds) rasterized pixels backprop to feats.

A zero ``g_rms`` means the path is detached/sparse-broken and cannot be used
for posterior guidance.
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


def _rms(t: torch.Tensor) -> float:
    return float(t.detach().pow(2).mean().sqrt())


def main() -> None:
    from core import _env  # noqa: F401
    import trellis.modules.sparse as sp
    from core.trellis_text import load_trellis_text_pipeline

    pipe = load_trellis_text_pipeline()
    dev = pipe.device
    flow = pipe.models["slat_flow_model"]
    dec_gs = pipe.models["slat_decoder_gs"]
    C = int(flow.in_channels)

    # Local 64^3 crop: global coords with x<64, y<64, rebased to the cube.
    coords_all = torch.load(
        "outputs/anchorworld_5x5_diagonal_daycity_forest_ot_logitblend_seed42/cache/world_coords.pt",
        weights_only=True,
    )
    m = (coords_all[:, 1] < 64) & (coords_all[:, 2] < 64)
    coords = coords_all[m].clone().to(dev)
    print(f"[probe] local points n={coords.shape[0]} C={C}")

    # A dummy env cond (null-ish): use the pipeline null cond for SLAT.
    env_cond = pipe.get_cond(["a terrain"])["cond"].to(dev)

    # ── Path 1: SLAT flow ───────────────────────────────────────────────────
    feats = torch.randn(coords.shape[0], C, device=dev, requires_grad=True)
    st = sp.SparseTensor(feats=feats, coords=coords.int())
    t = 0.5
    tb = torch.full((1,), 1000 * t, device=dev)
    v = flow(st, tb, env_cond, None)
    g1 = torch.autograd.grad(v.feats.sum(), feats, retain_graph=True, allow_unused=True)[0]
    print(f"[probe] 1 flow:        vfeats requires_grad={v.feats.requires_grad} "
          f"g_rms={_rms(g1) if g1 is not None else 0.0:.3e}")

    # ── Path 2: Gaussian decoder ────────────────────────────────────────────
    feats2 = torch.randn(coords.shape[0], C, device=dev, requires_grad=True)
    st2 = sp.SparseTensor(feats=feats2, coords=coords.int())
    gauss = dec_gs(st2)[0]
    xyz = gauss.get_xyz
    opa = gauss.get_opacity
    g2x = torch.autograd.grad(xyz.sum(), feats2, retain_graph=True, allow_unused=True)[0]
    g2o = torch.autograd.grad(opa.sum(), feats2, retain_graph=True, allow_unused=True)[0]
    print(f"[probe] 2 decoder xyz: requires_grad={xyz.requires_grad} "
          f"g_rms={_rms(g2x) if g2x is not None else 0.0:.3e}")
    print(f"[probe] 2 decoder opa: requires_grad={opa.requires_grad} "
          f"g_rms={_rms(g2o) if g2o is not None else 0.0:.3e}")

    feats3 = torch.randn(coords.shape[0], C, device=dev, requires_grad=True)
    st3 = sp.SparseTensor(feats=feats3, coords=coords.int())
    gauss3 = dec_gs(st3)[0]
    sh = gauss3.get_features
    g3 = torch.autograd.grad(sh.sum(), feats3, allow_unused=True)[0]
    print(f"[probe] 2 decoder sh:  requires_grad={sh.requires_grad} "
          f"g_rms={_rms(g3) if g3 is not None else 0.0:.3e}")


if __name__ == "__main__":
    main()
