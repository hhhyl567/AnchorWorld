"""Seed sweep: CPU-RNG noise (native convention) vs CUDA-RNG noise (ours).

For each seed, sample SS with the identical loop and score how "two-shell"
the occupancy is:
  shell_score = occ(y in [4,16) U [44,56]) / occ(y in [24,40))
  gap_rate    = fraction of planar columns with an internal y-gap >= 12
A clean centered diorama has most mass in the middle -> low shell_score.
"""
from __future__ import annotations

import numpy as np
import torch

from core import _env  # noqa: F401
from core.trellis_text import load_trellis_text_pipeline
from trellis.pipelines.samplers import FlowEulerSampler
from scripts.diag_single_window import PROMPTS

torch.set_grad_enabled(False)


def infer(sampler, model, z, t, cond, step_idx):
    return FlowEulerSampler._inference_model(sampler, model, z, t, cond, step_idx)


def t_pairs(steps=25, rescale_t=3.0):
    t = np.linspace(1.0, 0.0, steps + 1)
    t = rescale_t * t / (1 + (rescale_t - 1) * t)
    return [(float(t[i]), float(t[i + 1])) for i in range(steps)]


def sample_occ(model, sampler, decoder, noise, cond, neg, pairs, cfg=7.5, interval=(0.5, 0.95)):
    z = noise
    for i, (t, tp) in enumerate(pairs):
        v = infer(sampler, model, z, t, cond, i)
        if interval[0] <= t <= interval[1]:
            vn = infer(sampler, model, z, t, neg, i)
            v = (1 + cfg) * v - cfg * vn
        z = z - (t - tp) * v
    vox = decoder(z) > 0
    return torch.argwhere(vox)[:, [0, 2, 3, 4]].int()[:, 1:]


def shell_metrics(xyz):
    xyz = xyz.cpu()
    y, x, z = xyz[:, 1].numpy(), xyz[:, 0].numpy(), xyz[:, 2].numpy()
    shell = ((y >= 4) & (y < 16) | (y >= 44) & (y < 56)).sum()
    middle = ((y >= 24) & (y < 40)).sum()
    score = shell / max(middle, 1)
    key = x.astype(np.int64) * 100000 + z.astype(np.int64)
    order = np.argsort(key)
    ks, ys = key[order], y[order]
    _, starts = np.unique(ks, return_index=True)
    gaps = []
    for j, s in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else len(ks)
        yy = np.unique(ys[s:e])
        if len(yy) >= 2:
            gaps.append(np.diff(yy).max())
    gap_rate = float((np.asarray(gaps) >= 12).mean()) if gaps else 0.0
    return len(y), float(score), gap_rate


def main():
    pipeline = load_trellis_text_pipeline()
    model, decoder, sampler = (
        pipeline.models["sparse_structure_flow_model"],
        pipeline.models["sparse_structure_decoder"],
        pipeline.sparse_structure_sampler,
    )
    device = pipeline.device
    reso, C = int(model.resolution), int(model.in_channels)
    c0 = pipeline.get_cond([PROMPTS["forest"]])
    cond, neg = c0["cond"].to(device), c0["neg_cond"].to(device)[:1]
    pairs = t_pairs()

    seeds = list(range(20))
    print(f"{'seed':>4} | {'-- CPU RNG (native) --':^34} | {'-- CUDA RNG (ours) --':^34}")
    print(f"{'':>4} | {'N':>7} {'shell':>7} {'gap%':>7} | {'N':>7} {'shell':>7} {'gap%':>7}")
    cpu_bad = cuda_bad = 0
    for s in seeds:
        g = torch.Generator(device="cpu").manual_seed(s)
        n_cpu = torch.randn(1, C, reso, reso, reso, generator=g, device="cpu").to(device)
        torch.manual_seed(s)
        n_cuda = torch.randn(1, C, reso, reso, reso, device=device)
        m_cpu = shell_metrics(sample_occ(model, sampler, decoder, n_cpu, cond, neg, pairs))
        m_cuda = shell_metrics(sample_occ(model, sampler, decoder, n_cuda, cond, neg, pairs))
        cpu_bad += m_cpu[1] > 1.5
        cuda_bad += m_cuda[1] > 1.5
        print(f"{s:>4} | {m_cpu[0]:>7} {m_cpu[1]:>7.2f} {m_cpu[2]*100:>6.1f} | "
              f"{m_cuda[0]:>7} {m_cuda[1]:>7.2f} {m_cuda[2]*100:>6.1f}")
    print(f"\ntwo-shell rate (shell_score>1.5):  CPU {cpu_bad}/{len(seeds)}   CUDA {cuda_bad}/{len(seeds)}")


if __name__ == "__main__":
    main()
