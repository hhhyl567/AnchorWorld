#!/usr/bin/env python
"""Offline residual-field OT diagnostics on A+ SS frames. No generation."""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from core.residual_field_ot import (
    apply_cfg,
    center_slot_index,
    fixed_support_barycenter,
    neighborhood_offsets,
    source_shifts,
)

ROOT = Path("/root/gpufree-data/StyleMorphWorld")
FRAMES = ROOT / "outputs" / "bary4_experiment" / "local_vel_ot_phase_a_plus" / "ss_frames"
OUT = ROOT / "outputs" / "bary4_experiment" / "residual_ot_phase_a"
CFG = ROOT / "configs" / "anchorworld_5x5_four_corners_daycity_blend_noonehot.json"
N_CENTERS = 256
RADIUS = 1
ELL = 1.0
MAX_ITER = 8
BETAS = (1.0, 0.25)
INITS = ("mean", "max_anchor")
GROUPS = ("Fv", "Fd", "Rv", "Rd")


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def _squeeze_pk(p: torch.Tensor) -> torch.Tensor:
    t = p.float()
    if t.ndim == 5:
        t = t[0]
    return t


def inspect_frames() -> list[dict]:
    pts = sorted(FRAMES.glob("frame_step*_t*.pt"))
    rows = []
    for path in pts:
        pack = torch.load(path, map_location="cpu", weights_only=False)
        meta = pack.get("meta", {})
        pks = [_squeeze_pk(p) for p in pack["pks"]]
        aw = pack["aw"].float()
        crop = pack["crop"].float()
        rows.append(
            {
                "file": path.name,
                "path": str(path),
                "keys": sorted(pack.keys()),
                "meta": meta,
                "n_pks": len(pks),
                "pk_shape": list(pks[0].shape),
                "aw_shape": list(aw.shape),
                "crop_shape": list(crop.shape),
                "pk_dtype": str(pks[0].dtype),
                "aw_sum_mean": float(aw.sum(-1).mean()),
            }
        )
    return rows


def load_frame(path: Path) -> dict:
    pack = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "pks": [_squeeze_pk(p) for p in pack["pks"]],
        "aw": pack["aw"].float(),
        "crop": pack["crop"].float(),
        "meta": pack["meta"],
    }


def pick_centers(aw: np.ndarray, radius: int, n: int) -> tuple[np.ndarray, dict]:
    x, y, z, k = aw.shape
    mixed = aw.max(axis=-1) < 1.0 - 1e-3
    interior = np.zeros_like(mixed)
    interior[radius : x - radius, radius : y - radius, radius : z - radius] = True
    cand = np.argwhere(mixed & interior)
    skipped = int((~mixed).sum())
    if cand.shape[0] == 0:
        raise RuntimeError("no interior mixed centers")
    n_use = min(n, int(cand.shape[0]))
    pick = cand[np.linspace(0, cand.shape[0] - 1, n_use).astype(np.int64)]
    return pick, {
        "n_candidates_interior_mixed": int(cand.shape[0]),
        "n_centers": int(n_use),
        "n_skipped_onehot": skipped,
        "n_mixed": int(mixed.sum()),
        "grid": [int(x), int(y), int(z)],
    }


def gather_nbhd(field: np.ndarray, ix, iy, iz, offsets: np.ndarray) -> np.ndarray:
    # field [C,X,Y,Z] → [M,C]; [K,C,X,Y,Z] → [K,M,C]
    if field.ndim == 4:
        chunks = [
            field[:, ix + int(off[0]), iy + int(off[1]), iz + int(off[2])]
            for off in offsets
        ]
        return np.stack(chunks, axis=0)
    chunks = [
        field[:, :, ix + int(off[0]), iy + int(off[1]), iz + int(off[2])]
        for off in offsets
    ]
    return np.stack(chunks, axis=1)


def neighbor_diff_rms(field: np.ndarray, ix, iy, iz, offsets, j0) -> float:
    c = gather_nbhd(field, ix, iy, iz, offsets)  # [M,C]
    return _rms(c - c[j0][None, :])


def run_solver_on_centers(
    vel: np.ndarray,
    v0: np.ndarray,
    aw: np.ndarray,
    centers: np.ndarray,
    offsets: np.ndarray,
    *,
    group: str,
    beta: float,
    scale: float,
    init: str,
    weak: bool,
) -> dict:
    j0 = center_slot_index(offsets)
    k = vel.shape[0]
    use_res = group.startswith("R")
    feats_src = vel - v0[None] if use_res else vel
    a0 = np.einsum("kcdhw,dhwk->cdhw", vel, aw)
    s_ctrl = np.zeros_like(a0)
    out = np.zeros_like(a0)
    stats = []
    t0 = time.perf_counter()
    rss0 = _rss_mb()
    for ix, iy, iz in centers:
        ix, iy, iz = int(ix), int(iy), int(iz)
        ww = aw[ix, iy, iz]
        feat = gather_nbhd(feats_src, ix, iy, iz, offsets)
        if weak:
            u0 = np.tensordot(ww / max(ww.sum(), 1e-12), feat, axes=(0, 0))
            perms = [np.arange(offsets.shape[0], dtype=np.int64) for _ in range(k)]
            rec = {
                "u_center": u0[j0],
                "perms": perms,
                "obj_hist": [0.0],
                "obj_identity": 0.0,
                "obj_final": 0.0,
                "n_iter": 0,
                "stable": True,
                "nan": False,
                "fallback": True,
            }
        else:
            rec = fixed_support_barycenter(
                feat, ww, offsets, beta=beta, ell=ELL, scale=scale, max_iter=MAX_ITER, init=init
            )
            rec["fallback"] = False
        u_c = rec["u_center"]
        if use_res:
            out[:, ix, iy, iz] = v0[:, ix, iy, iz] + u_c
        else:
            out[:, ix, iy, iz] = u_c
        d_nb = gather_nbhd(vel - v0[None], ix, iy, iz, offsets)
        s_ctrl[:, ix, iy, iz] = v0[:, ix, iy, iz] + np.tensordot(
            ww / max(ww.sum(), 1e-12), d_nb.mean(axis=1), axes=(0, 0)
        )
        nid = []
        sh = []
        sh_c = []
        cross_n = 0
        cross_d = 0
        labels = aw.argmax(axis=-1)
        xsz, ysz, zsz = labels.shape
        for ki, perm in enumerate(rec["perms"]):
            if ww[ki] < 1e-12:
                continue
            nid.append(float(np.mean(perm != np.arange(len(perm)))))
            ss = source_shifts(offsets, perm)
            sh.extend(ss.tolist())
            sh_c.append(float(ss[j0]))
            for j, pj in enumerate(perm):
                ox, oy, oz = (int(offsets[j][0]), int(offsets[j][1]), int(offsets[j][2]))
                px, py, pz = (int(offsets[pj][0]), int(offsets[pj][1]), int(offsets[pj][2]))
                sx_, sy_, sz_ = ix + ox, iy + oy, iz + oz
                dx_, dy_, dz_ = ix + px, iy + py, iz + pz
                if not (0 <= sx_ < xsz and 0 <= sy_ < ysz and 0 <= sz_ < zsz):
                    continue
                if not (0 <= dx_ < xsz and 0 <= dy_ < ysz and 0 <= dz_ < zsz):
                    continue
                cross_d += 1
                if labels[dx_, dy_, dz_] != labels[sx_, sy_, sz_]:
                    cross_n += 1
        stats.append(
            {
                "non_id": float(np.mean(nid) if nid else 0.0),
                "src_shift": float(np.mean(sh) if sh else 0.0),
                "center_src_shift": float(np.mean(sh_c) if sh_c else 0.0),
                "cross_label": float(cross_n / max(cross_d, 1)),
                "cross_denom": int(cross_d),
                "obj_final": float(rec["obj_final"]),
                "obj_identity": float(rec["obj_identity"]),
                "n_iter": int(rec["n_iter"]),
                "stable": bool(rec["stable"]),
                "nan": bool(rec["nan"]),
                "center_changed": float(
                    np.sqrt(np.mean((out[:, ix, iy, iz] - a0[:, ix, iy, iz]) ** 2))
                ),
            }
        )
    cpu_s = time.perf_counter() - t0
    mask = np.zeros(a0.shape[1:], dtype=bool)
    for ix, iy, iz in centers:
        mask[int(ix), int(iy), int(iz)] = True
    diff_a0 = out[:, mask] - a0[:, mask]
    diff_s = out[:, mask] - s_ctrl[:, mask]
    mix_res = (vel - v0[None])[:, :, mask]
    mix_res_rms = _rms(np.einsum("kcn,nk->cn", mix_res, aw[mask]))
    blend_rms = _rms(a0[:, mask])
    abs_rms = _rms(diff_a0)
    return {
        "group": group,
        "beta": beta,
        "init": init,
        "scale": scale,
        "weak_fallback": weak,
        "cpu_seconds": cpu_s,
        "rss_delta_mb": _rss_mb() - rss0,
        "n_centers": int(centers.shape[0]),
        "mean_non_identity_rate": float(np.mean([s["non_id"] for s in stats])),
        "mean_source_shift_vox": float(np.mean([s["src_shift"] for s in stats])),
        "mean_center_source_shift_vox": float(np.mean([s["center_src_shift"] for s in stats])),
        "mean_cross_label_frac": float(np.mean([s.get("cross_label", 0.0) for s in stats])),
        "cross_label_denom_sum": int(sum(s.get("cross_denom", 0) for s in stats)),
        "frac_stable": float(np.mean([s["stable"] for s in stats])),
        "n_nan": int(sum(s["nan"] for s in stats)),
        "mean_n_iter": float(np.mean([s["n_iter"] for s in stats])),
        "mean_obj_final": float(np.mean([s["obj_final"] for s in stats])),
        "mean_obj_identity": float(np.mean([s["obj_identity"] for s in stats])),
        "mean_obj_drop": float(
            np.mean([s["obj_identity"] - s["obj_final"] for s in stats])
        ),
        "abs_rms_vs_a0": abs_rms,
        "rel_rms_vs_blend": abs_rms / max(blend_rms, 1e-8),
        "rel_rms_vs_mixed_residual": abs_rms / max(mix_res_rms, 1e-8),
        "abs_rms_vs_S": _rms(diff_s),
        "mean_center_abs_vs_a0": float(np.mean([s["center_changed"] for s in stats])),
        "identity_matching": bool(np.mean([s["non_id"] for s in stats]) < 1e-12),
        "per_center": stats,
        "out_at_centers": out[:, mask],
        "a0_at_centers": a0[:, mask],
        "s_at_centers": s_ctrl[:, mask],
        "center_coords": centers,
        "mask": mask,
        "out_vol": out,
    }


def plot_maps(frame_tag: str, runs: list[dict], shape) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    midz = shape[2] // 2
    cols = ["Fv", "Fd", "Rv", "Rd"]
    for bi, beta in enumerate(BETAS):
        for gi, g in enumerate(cols):
            run = next(
                r
                for r in runs
                if r["group"] == g and abs(r["beta"] - beta) < 1e-9 and r["init"] == "mean"
            )
            tmp = np.zeros(shape)
            sh = np.zeros(shape)
            for (ix, iy, iz), st in zip(run["center_coords"], run["per_center"]):
                tmp[int(ix), int(iy), int(iz)] = st["center_changed"]
                sh[int(ix), int(iy), int(iz)] = st["center_src_shift"]
            axes[bi, gi].imshow(tmp[:, :, midz].T, origin="lower")
            axes[bi, gi].set_title(f"{g} β={beta:g} |Δv| z={midz}")
            if bi == 1:
                axes[2, gi].imshow(sh[:, :, midz].T, origin="lower")
                axes[2, gi].set_title(f"{g} β={beta:g} ctr shift")
    fig.suptitle(frame_tag + " mean-init")
    fig.tight_layout()
    fig.savefig(OUT / f"maps_{frame_tag}.png", dpi=120)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    insp = inspect_frames()
    (OUT / "frame_inspect.json").write_text(json.dumps(insp, indent=2, default=float))

    offsets = neighborhood_offsets(RADIUS, dim=3)
    j0 = center_slot_index(offsets)

    summary_frames = []
    pts = sorted(FRAMES.glob("frame_step*_t*.pt"))
    cached = all((OUT / f"v0_{p.stem}.pt").exists() for p in pts)
    pipeline = None
    if not cached:
        from core import _env  # noqa: F401
        from core.anchor_encoder import encode_text_anchors_to_cache
        from core.k_cond_sampler import stack_conds
        from core.trellis_text import load_trellis_text_pipeline
        from core.anchorworld.world_multidiffusion import _infer_v

        cfg = json.loads(CFG.read_text())
        pipeline = load_trellis_text_pipeline()
        device = pipeline.device
        flow = pipeline.models["sparse_structure_flow_model"]
        sampler = pipeline.sparse_structure_sampler
        anchors = cfg["anchors"]
        cache_dir = str(ROOT / "outputs" / "aw_ss_vel_dump_a_plus" / "cache")
        caches = encode_text_anchors_to_cache(
            pipeline,
            [{"id": a["id"], "prompt": a["prompt"], "label": a.get("label", a["id"])} for a in anchors],
            cache_dir,
        )
        ids = [a["id"] for a in anchors]
        merged = stack_conds([caches[i]["cond"] for i in ids])
        cond = merged["cond"].to(device)
        neg = merged["neg_cond"].to(device)[:1]

    all_id = True
    all_rel = True
    fd_rd_move = False
    fr_same = True

    for path in pts:
        fr = load_frame(path)
        pks = fr["pks"]
        aw_t = fr["aw"]
        meta = fr["meta"]
        t = float(meta["t"])
        step = int(meta["step_idx"])
        v0_path = OUT / f"v0_{path.stem}.pt"
        if cached:
            pack_v0 = torch.load(v0_path, map_location="cpu", weights_only=False)
            v0_t = pack_v0["v0"]
            pk_err = pack_v0.get("pk_recompute_max_abs", [])
            infer_peak = 0.0
        else:
            crop = fr["crop"]
            if crop.ndim == 4:
                crop = crop.unsqueeze(0)
            crop = crop.to(device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                recomputed = []
                for k in range(cond.shape[0]):
                    recomputed.append(
                        _infer_v(sampler, flow, crop, t, cond[k : k + 1], step)[0].detach().cpu()
                    )
                v0_t = _infer_v(sampler, flow, crop, t, neg, step)[0].detach().cpu()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                infer_peak = torch.cuda.max_memory_allocated() / 1024**2
            else:
                infer_peak = 0.0
            pk_err = [float((recomputed[i] - pks[i].cpu()).abs().max()) for i in range(len(pks))]
            torch.save({"v0": v0_t, "meta": meta, "pk_recompute_max_abs": pk_err}, v0_path)
        vel = torch.stack([p.cpu() for p in pks], 0).numpy().astype(np.float64)
        v0 = v0_t.numpy().astype(np.float64)
        aw = aw_t.cpu().numpy().astype(np.float64)
        d = vel - v0[None]
        s_v = max(_rms(vel), 1e-8)
        s_d = max(_rms(d), 1e-8)
        weak = (s_d / s_v) < 1e-5
        centers, cinfo = pick_centers(aw, RADIUS, N_CENTERS)
        np.save(OUT / f"centers_{path.stem}.npy", centers)

        v0_nb = []
        d_nb = []
        d_spread = []
        for ix, iy, iz in centers:
            ix, iy, iz = int(ix), int(iy), int(iz)
            v0_nb.append(neighbor_diff_rms(v0, ix, iy, iz, offsets, j0))
            ds = []
            for k in range(vel.shape[0]):
                ds.append(neighbor_diff_rms(d[k], ix, iy, iz, offsets, j0))
            d_nb.append(float(np.mean(ds)))
            db = np.tensordot(aw[ix, iy, iz], d[:, :, ix, iy, iz], axes=(0, 0))
            d_spread.append(_rms(d[:, :, ix, iy, iz] - db[None]))

        a0 = np.einsum("kcdhw,dhwk->cdhw", vel, aw)
        off0 = np.array([[0.0, 0.0, 0.0]])
        a2_err = []
        for ix, iy, iz in centers:
            ix, iy, iz = int(ix), int(iy), int(iz)
            feat = vel[:, :, ix, iy, iz][:, None, :]
            rec = fixed_support_barycenter(
                feat, aw[ix, iy, iz], off0, beta=1.0, ell=ELL, scale=s_v, max_iter=2, init="mean"
            )
            a2_err.append(_rms(rec["u_center"] - a0[:, ix, iy, iz]))

        scale_of = {"Fv": s_v, "Fd": s_d, "Rv": s_v, "Rd": s_d}
        runs = []
        for g in GROUPS:
            for beta in BETAS:
                for init in INITS:
                    rec = run_solver_on_centers(
                        vel,
                        v0,
                        aw,
                        centers,
                        offsets,
                        group=g,
                        beta=beta,
                        scale=scale_of[g],
                        init=init,
                        weak=weak,
                    )
                    slim = {kk: vv for kk, vv in rec.items() if kk not in ("out_at_centers", "a0_at_centers", "s_at_centers", "mask", "out_vol", "per_center", "center_coords")}
                    slim["n_per_center"] = len(rec["per_center"])
                    (OUT / f"run_{path.stem}_{g}_b{beta:g}_{init}.json").write_text(
                        json.dumps(slim, indent=2, default=float)
                    )
                    runs.append(rec)
                    if not rec["identity_matching"]:
                        all_id = False
                    if rec["rel_rms_vs_blend"] > 1e-5:
                        all_rel = False
                    if g in ("Fd", "Rd") and rec["mean_center_source_shift_vox"] > 1e-6:
                        fd_rd_move = True

        # same-scale F vs R difference
        for beta in BETAS:
            for init in INITS:
                fv = next(r for r in runs if r["group"] == "Fv" and r["init"] == init and abs(r["beta"] - beta) < 1e-9)
                rv = next(r for r in runs if r["group"] == "Rv" and r["init"] == init and abs(r["beta"] - beta) < 1e-9)
                if abs(fv["rel_rms_vs_blend"] - rv["rel_rms_vs_blend"]) > 1e-5:
                    fr_same = False

        plot_maps(path.stem, runs, aw.shape[:3])
        # matrix table for mean init
        matrix = []
        for g in GROUPS:
            for beta in BETAS:
                for init in INITS:
                    r = next(x for x in runs if x["group"] == g and x["init"] == init and abs(x["beta"] - beta) < 1e-9)
                    matrix.append(
                        {
                            "group": g,
                            "beta": beta,
                            "init": init,
                            "non_id": r["mean_non_identity_rate"],
                            "src": r["mean_source_shift_vox"],
                            "ctr_src": r["mean_center_source_shift_vox"],
                            "cross": r.get("mean_cross_label_frac", 0.0),
                            "rel_a0": r["rel_rms_vs_blend"],
                            "rel_res": r["rel_rms_vs_mixed_residual"],
                            "vs_S": r["abs_rms_vs_S"],
                            "obj_drop": r["mean_obj_drop"],
                            "stable": r["frac_stable"],
                            "cpu_s": r["cpu_seconds"],
                        }
                    )
        cfg_on = bool(meta.get("cfg_would_apply"))
        g = 7.5
        blend_cfg = apply_cfg(a0, v0, g, cfg_on)
        # radius0 + cfg vs blend cfg at one center
        ix, iy, iz = map(int, centers[0])
        r0_cfg_err = float(np.max(np.abs(apply_cfg(a0[:, ix, iy, iz], v0[:, ix, iy, iz], g, cfg_on) - blend_cfg[:, ix, iy, iz])))

        summary_frames.append(
            {
                "file": path.name,
                "meta": meta,
                "pk_recompute_max_abs": pk_err,
                "pk_recompute_dtype": str(pks[0].dtype),
                "infer_cuda_peak_mb": float(infer_peak),
                "s_v": s_v,
                "s_d": s_d,
                "s_d_over_s_v": s_d / s_v,
                "weak_signal": weak,
                "centers": cinfo,
                "v0_neighbor_diff_rms": float(np.mean(v0_nb)),
                "residual_neighbor_diff_rms": float(np.mean(d_nb)),
                "anchor_residual_spread_rms": float(np.mean(d_spread)),
                "a2_vs_a0": float(np.mean(a2_err)),
                "radius0_cfg_max_abs": r0_cfg_err,
                "matrix": matrix,
            }
        )

    payload = {
        "numeric_cpu_tests": "tests/test_residual_field_ot.py",
        "frames": summary_frames,
        "all_identity_matching": all_id,
        "all_center_rel_le_1e-5": all_rel,
        "fd_rd_transport_observed": fd_rd_move,
        "same_scale_f_r_rel_diff_gt_1e-5": (not fr_same),
        "phase_generation_started": False,
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, default=float))

    lines = ["# residual OT phase A measured facts", ""]
    lines.append(f"- reused frames: {[p.name for p in pts]}")
    lines.append(f"- all identity matching: {all_id}")
    lines.append(f"- all center rel vs blend <=1e-5: {all_rel}")
    lines.append(f"- Fd/Rd source shift observed: {fd_rd_move}")
    lines.append(f"- same-scale F vs R rel-diff >1e-5: {not fr_same}")
    lines.append("- generation: not started")
    lines.append("")
    for fr in summary_frames:
        lines.append(f"## {fr['file']} t={fr['meta']['t']}")
        lines.append(f"- pk recompute max abs: {fr['pk_recompute_max_abs']}")
        lines.append(f"- s_v={fr['s_v']} s_d={fr['s_d']} ratio={fr['s_d_over_s_v']} weak={fr['weak_signal']}")
        lines.append(f"- v0 neigh diff RMS={fr['v0_neighbor_diff_rms']} d neigh={fr['residual_neighbor_diff_rms']} d spread={fr['anchor_residual_spread_rms']}")
        lines.append(f"- centers {fr['centers']} infer CUDA peak MiB {fr['infer_cuda_peak_mb']}")
        lines.append(f"- radius0+CFG vs blend+CFG max abs {fr['radius0_cfg_max_abs']}")
        for row in fr["matrix"]:
            lines.append(
                f"- {row['group']} β={row['beta']} init={row['init']} non_id={row['non_id']} "
                f"src={row['src']} ctr_src={row['ctr_src']} cross={row.get('cross', 0)} rel_a0={row['rel_a0']} "
                f"rel_res={row['rel_res']} vs_S={row['vs_S']} obj_drop={row['obj_drop']} "
                f"stable={row['stable']} cpu_s={row['cpu_s']}"
            )
        lines.append("")
    (OUT / "result.md").write_text("\n".join(lines) + "\n")
    print((OUT / "result.md").read_text())


if __name__ == "__main__":
    main()
