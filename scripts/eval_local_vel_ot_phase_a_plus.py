#!/usr/bin/env python
"""Offline A+ OT on dumped SS trajectory frames (CPU Hungarian)."""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from core.local_velocity_ot import local_velocity_ot_fuse, rms

ROOT = Path("/root/gpufree-data/StyleMorphWorld")
OUT = ROOT / "outputs" / "bary4_experiment" / "local_vel_ot_phase_a_plus"
FRAMES = OUT / "ss_frames"


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _frame_metrics(pks: list[torch.Tensor], aw: torch.Tensor) -> dict:
    k = len(pks)
    blend = sum(pks[i] * aw[..., i] for i in range(k))
    c = pks[0].shape[0]
    resp = torch.zeros(pks[0].shape[1:])
    for i in range(k):
        d = pks[i] - blend
        resp = resp + aw[..., i] * d.square().mean(dim=0)
    resp = resp.clamp_min(0).sqrt()
    mixed = aw.max(dim=-1).values < 1.0 - 1e-3
    ent = -(aw.clamp_min(1e-12) * aw.clamp_min(1e-12).log()).sum(-1)
    return {
        "anchor_response_mean": float(resp.mean()),
        "anchor_response_mean_mixed": float(resp[mixed].mean()) if bool(mixed.any()) else 0.0,
        "rel_response_to_blend_rms": float(resp.mean() / max(rms(blend), 1e-8)),
        "mixed_frac": float(mixed.float().mean()),
        "weight_entropy_mean": float(ent.mean()),
        "n_mixed": int(mixed.sum()),
        "blend_rms": rms(blend),
        "channels": int(c),
    }


def _run_fuse(pks, aw, **kw):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rss0 = _rss_mb()
    fused, st = local_velocity_ot_fuse(pks, aw, **kw)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        gpu_peak = torch.cuda.max_memory_allocated() / 1024**2
    else:
        gpu_peak = 0.0
    st["cpu_seconds"] = time.perf_counter() - t0
    st["cpu_rss_mb_after"] = _rss_mb()
    st["cpu_rss_mb_delta"] = st["cpu_rss_mb_after"] - rss0
    st["cuda_peak_mb_during_fuse"] = float(gpu_peak)
    st["solver"] = "cpu_hungarian"
    return fused, st


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pts = sorted(FRAMES.glob("frame_step*_t*.pt"))
    if len(pts) != 3:
        raise SystemExit(f"expected 3 frames, got {len(pts)} in {FRAMES}")
    sched = json.loads((FRAMES / "dump_schedule.json").read_text())
    rows = []
    all_identity = True
    all_rel_le = True
    mid_idx = 1
    for fi, path in enumerate(pts):
        pack = torch.load(path, map_location="cpu", weights_only=False)
        pks = [p[0].float() if p.ndim == 5 else p.float() for p in pack["pks"]]
        aw = pack["aw"].float()
        meta = pack["meta"]
        fm = _frame_metrics(pks, aw)
        sv = rms(torch.stack(pks, 0))
        blend = sum(pks[i] * aw[..., i] for i in range(len(pks)))
        a0, st_a0 = _run_fuse(pks, aw, radius=0, sigma_v=sv)
        a0_err = float((a0 - blend).abs().max())
        rec = {
            "file": path.name,
            "meta": meta,
            "frame_metrics": fm,
            "sigma_v_shared": sv,
            "a0_independent_blend_max_abs": a0_err,
            "a0_stats": st_a0,
            "runs": [],
        }
        for sx in (1.0, 2.0):
            fused, st = _run_fuse(
                pks, aw, radius=1, sigma_x=sx, sigma_v=sv, max_iter=6, init="mean"
            )
            st["sigma_x"] = sx
            rec["runs"].append(st)
            if not st.get("identity_matching", False):
                all_identity = False
            if st["rel_rms_vs_blend"] > 1e-5:
                all_rel_le = False
        rec["a2_radius0_vs_a0_max_abs"] = a0_err
        rows.append(rec)
        (OUT / f"ot_{path.stem}.json").write_text(
            json.dumps(rec, indent=2, default=float)
        )

    extra = None
    if all_identity and all_rel_le:
        pack = torch.load(pts[mid_idx], map_location="cpu", weights_only=False)
        pks = [p[0].float() if p.ndim == 5 else p.float() for p in pack["pks"]]
        aw = pack["aw"].float()
        w_np = aw.numpy()
        mixed = np.argwhere(w_np.max(axis=-1) < 1.0 - 1e-3)
        n = min(256, int(mixed.shape[0]))
        pick = mixed[np.linspace(0, mixed.shape[0] - 1, n).astype(np.int64)] if n else mixed
        sv = rms(torch.stack(pks, 0))
        fused_m, st_m = _run_fuse(
            pks, aw, radius=1, sigma_x=1.0, sigma_v=sv, max_iter=6, init="mean",
            solve_indices=pick,
        )
        fused_a, st_a = _run_fuse(
            pks, aw, radius=1, sigma_x=1.0, sigma_v=sv, max_iter=6, init="max_anchor",
            solve_indices=pick,
        )
        extra = {
            "n_sampled": int(n),
            "sample_indices": pick.tolist(),
            "mean_init": st_m,
            "max_anchor_init": st_a,
            "fused_max_abs_diff": float((fused_m - fused_a).abs().max()),
        }
        (OUT / "mid_init_diagnostic.json").write_text(json.dumps(extra, indent=2, default=float))

    ts = [r["meta"]["t"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for sx, marker in ((1.0, "o"), (2.0, "s")):
        rel = []
        nid = []
        src = []
        for r in rows:
            st = next(x for x in r["runs"] if abs(x["sigma_x"] - sx) < 1e-9)
            rel.append(st["rel_rms_vs_blend"])
            nid.append(st["non_identity_rate"])
            src.append(st["mean_source_shift_vox"])
        axes[0].plot(ts, rel, marker=marker, label=f"sigma_x={sx:g}")
        axes[1].plot(ts, nid, marker=marker, label=f"sigma_x={sx:g}")
        axes[2].plot(ts, src, marker=marker, label=f"sigma_x={sx:g}")
    axes[0].set_title("rel RMS vs blend")
    axes[1].set_title("non-identity rate")
    axes[2].set_title("mean source shift (vox)")
    for ax in axes:
        ax.set_xlabel("t")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ot_vs_t.png", dpi=120)
    plt.close(fig)

    summary = {
        "formula_version": "2026-10-09-A+",
        "dump_schedule": sched,
        "frames": rows,
        "all_identity_matching": all_identity,
        "all_center_rel_le_1e-5": all_rel_le,
        "mid_init_diagnostic_ran": extra is not None,
        "phase_b_started": False,
        "ss_to_world_scale": rows[0]["meta"]["ss_scale"] if rows else None,
        "note_units": "source/bary shifts in SS voxels; ss_scale maps SS to world voxels",
    }
    (OUT / "phase_a_plus_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    lines = [
        "# local vel OT phase A+ measured facts",
        "",
        f"- formula version: 2026-10-09 A+ (center-support readout)",
        f"- frames: {len(rows)}; dump semantic pre-CFG; CFG after fuse, interval {sched.get('cfg_interval')}",
        f"- picked steps {sched.get('picked_steps')} t {sched.get('picked_t')}",
        f"- all identity matching: {all_identity}",
        f"- all center rel RMS <= 1e-5: {all_rel_le}",
        f"- phase B started: false",
        "",
    ]
    for r in rows:
        lines.append(f"## {r['file']} t={r['meta']['t']} step={r['meta']['step_idx']} power={r['meta']['blend_power']}")
        lines.append(f"- independent A0 max abs vs einsum blend: {r['a0_independent_blend_max_abs']}")
        lines.append(f"- mixed_frac={r['frame_metrics']['mixed_frac']} n_mixed={r['frame_metrics']['n_mixed']}")
        lines.append(f"- anchor_response_mean={r['frame_metrics']['anchor_response_mean']}")
        for st in r["runs"]:
            lines.append(
                f"- sigma_x={st['sigma_x']} n_solved={st['n_solved']} "
                f"non_id={st['non_identity_rate']} src_shift={st['mean_source_shift_vox']} "
                f"rel_rms={st['rel_rms_vs_blend']} abs_rms={st['rms_vs_blend']} "
                f"cross_label={st['cross_label_frac']} denom={st['cross_label_denom']} "
                f"cpu_s={st['cpu_seconds']} rss_delta_mb={st['cpu_rss_mb_delta']} "
                f"cuda_peak_mb={st['cuda_peak_mb_during_fuse']}"
            )
        lines.append("")
    if extra is not None:
        lines.append("## mid-frame max_anchor init (up to 256 mixed voxels)")
        lines.append(f"- n_sampled={extra['n_sampled']}")
        lines.append(f"- mean_init non_id={extra['mean_init']['non_identity_rate']} rel={extra['mean_init']['rel_rms_vs_blend']}")
        lines.append(f"- max_anchor non_id={extra['max_anchor_init']['non_identity_rate']} rel={extra['max_anchor_init']['rel_rms_vs_blend']}")
        lines.append(f"- fused_max_abs_diff={extra['fused_max_abs_diff']}")
    (OUT / "result.md").write_text("\n".join(lines) + "\n")
    print((OUT / "result.md").read_text())


if __name__ == "__main__":
    main()
