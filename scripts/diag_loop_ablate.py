"""Numerical A/B: native FlowEuler sampler vs our multidiffusion SS loop.

Feeds the SAME initial noise to both and compares occupancy stats, so any
difference is attributable to loop semantics (not RNG realization).

Also ablates, inside our loop semantics:
  - kernel normalization on/off (on by default; off = raw fused velocity)
  - noise device cpu-then-cuda vs cuda-direct
"""
from __future__ import annotations

import os
import numpy as np
import torch

from core import _env  # noqa: F401
from core.trellis_text import load_trellis_text_pipeline
from trellis.pipelines.samplers import FlowEulerSampler
from scripts.diag_single_window import PROMPTS, ss_y_report


def infer(sampler, model, z, t, cond, step_idx):
    return FlowEulerSampler._inference_model(sampler, model, z, t, cond, step_idx)

import trellis.modules.sparse as sp  # noqa: F401 (ensures trellis path)

torch.set_grad_enabled(False)


def native_sample(model, sampler, decoder, noise, cond, neg, t_pairs, cfg, interval):
    z = noise.clone()
    for step_idx, (t, t_prev) in enumerate(t_pairs):
        pred = infer(sampler, model, z, t, cond, step_idx)
        if interval[0] <= t <= interval[1]:
            neg_pred = infer(sampler, model, z, t, neg, step_idx)
            pred = (1 + cfg) * pred - cfg * neg_pred
        z = z - (t - t_prev) * pred
    return decoder(z) > 0


def our_loop(model, sampler, decoder, noise, cond, neg, t_pairs, cfg, interval, kernel):
    z = noise.clone()
    for step_idx, (t, t_prev) in enumerate(t_pairs):
        fused = infer(sampler, model, z, t, cond, step_idx)
        if interval[0] <= t <= interval[1]:
            neg_pred = infer(sampler, model, z, t, neg, step_idx)
            fused = (1 + cfg) * fused - cfg * neg_pred
        # 1 window: kernel normalization is algebraically identity; test both
        acc = fused * kernel
        wsum = kernel
        vel = acc / wsum.clamp_min(1e-8)
        z = z - (t - t_prev) * vel
    return decoder(z) > 0


def t_schedule(steps=25, rescale_t=3.0):
    t = np.linspace(1.0, 0.0, steps + 1)
    t = rescale_t * t / (1 + (rescale_t - 1) * t)
    return [(float(t[i]), float(t[i + 1])) for i in range(steps)]


def stats(vox, label):
    coords = torch.argwhere(vox)[:, [0, 2, 3, 4]].int()
    ss_y_report(coords[:, 1:].cpu().numpy(), label)


def main():
    pipeline = load_trellis_text_pipeline()
    model = pipeline.models["sparse_structure_flow_model"]
    decoder = pipeline.models["sparse_structure_decoder"]
    sampler = pipeline.sparse_structure_sampler
    device = pipeline.device
    reso = int(model.resolution)
    C = int(model.in_channels)
    cond0 = pipeline.get_cond([PROMPTS["forest"]])
    cond = cond0["cond"].to(device)
    neg = cond0["neg_cond"].to(device)[:1]

    kernel = torch.ones(1, 1, reso, reso, reso, device=device)  # identity kernel
    pairs = t_schedule()

    for seed in (42, 1, 7):
        print("=" * 70, "seed", seed)
        g = torch.Generator(device="cpu").manual_seed(seed)
        noise_cpu = torch.randn(1, C, reso, reso, reso, generator=g, device="cpu").to(device)

        torch.manual_seed(seed)
        noise_cuda = torch.randn(1, C, reso, reso, reso, device=device)

        interval = (0.5, 0.95)
        v1 = native_sample(model, sampler, decoder, noise_cpu, cond, neg, pairs, 7.5, interval)
        stats(v1, "native (cpu noise)")
        v2 = our_loop(model, sampler, decoder, noise_cpu, cond, neg, pairs, 7.5, interval, kernel)
        stats(v2, "our-loop (cpu noise, identity k)")
        v3 = our_loop(model, sampler, decoder, noise_cuda, cond, neg, pairs, 7.5, interval, kernel)
        stats(v3, "our-loop (cuda noise, identity k)")
        print("  native==our(cpu)?", torch.equal(v1, v2))


if __name__ == "__main__":
    main()
