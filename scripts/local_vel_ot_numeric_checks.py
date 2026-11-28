#!/usr/bin/env python
"""CPU numerical checks for local velocity OT (no generator)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from core.local_velocity_ot import (
    center_support_index,
    first_moment_velocity,
    hungarian_barycenter_with_stats,
    local_velocity_ot_fuse,
)

ROOT = Path("/root/gpufree-data/StyleMorphWorld")
OUT = ROOT / "outputs" / "bary4_experiment" / "local_vel_ot_phase_a_plus"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    report: dict = {}
    torch.manual_seed(0)
    k, c, n = 3, 4, 5
    vels = [torch.randn(c, n, n, n) for _ in range(k)]
    w = torch.rand(n, n, n, k)
    w = w / w.sum(-1, keepdim=True)
    fused0, st0 = local_velocity_ot_fuse(vels, w, radius=0)
    blend = sum(vels[i] * w[..., i] for i in range(k))
    report["radius0_vs_independent_blend_max_abs"] = float((fused0 - blend).abs().max())
    report["radius0_non_identity_rate"] = st0["non_identity_rate"]

    base = torch.randn(2, 4, 4, 4)
    vels_id = [base.clone() for _ in range(3)]
    w_id = torch.tensor([0.5, 0.3, 0.2]).view(1, 1, 1, 3).expand(4, 4, 4, 3).contiguous()
    fused_id, st_id = local_velocity_ot_fuse(vels_id, w_id, radius=1, max_iter=6)
    report["identical_max_abs_vs_base"] = float((fused_id - base).abs().max())
    report["identical_source_shift"] = st_id["mean_source_shift_vox"]
    report["identical_non_identity_rate"] = st_id["non_identity_rate"]
    report["identical_cross_label_frac"] = st_id["cross_label_frac"]

    k0 = np.array([[-1.0, -10.0], [1.0, 10.0]])
    k1 = np.array([[-1.0, 10.0], [1.0, -10.0]])
    supports = np.stack([k0, k1], axis=0)
    ww = np.array([0.5, 0.5])
    z_mean, p_mean, _ = hungarian_barycenter_with_stats(supports, ww, max_iter=6, init="mean")
    z_as, p_as, _ = hungarian_barycenter_with_stats(supports, ww, max_iter=6, init=0)
    z_id = 0.5 * k0 + 0.5 * k1
    z_sw = np.stack([0.5 * k0[0] + 0.5 * k1[1], 0.5 * k0[1] + 0.5 * k1[0]])
    report["two_point"] = {
        "mean_init_identity": bool(all(np.array_equal(p, np.arange(2)) for p in p_mean)),
        "mean_init_z": z_mean.tolist(),
        "identity_z": z_id.tolist(),
        "swap_z": z_sw.tolist(),
        "asym_init_perms": [p.tolist() for p in p_as],
        "asym_init_z": z_as.tolist(),
        "first_moment_identity": float(first_moment_velocity(z_id, 1)[0]),
        "first_moment_swap": float(first_moment_velocity(z_sw, 1)[0]),
        "center_readout_identity": float(z_id[center_support_index(z_id, 1), 1]),
        "center_readout_swap": float(z_sw[center_support_index(z_sw, 1), 1]),
    }
    z_man = np.array([[0.0, 3.0], [2.0, -1.0], [-0.5, 8.0]])
    report["manual_moment_vs_center"] = {
        "mean_u": float(first_moment_velocity(z_man, 1)[0]),
        "center_j": int(center_support_index(z_man, 1)),
        "center_u": float(z_man[center_support_index(z_man, 1), 1]),
    }
    path = OUT / "numeric_checks.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
