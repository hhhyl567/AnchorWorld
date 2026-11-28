#!/usr/bin/env python
"""E1/E2 follow-up: smoothness equivalence and init selection. Offline only."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from core.residual_field_ot import (
    center_slot_index,
    fixed_support_barycenter,
    neighborhood_offsets,
)

ROOT = Path("/root/gpufree-data/StyleMorphWorld")
FRAMES = ROOT / "outputs" / "bary4_experiment" / "local_vel_ot_phase_a_plus" / "ss_frames"
PREV = ROOT / "outputs" / "bary4_experiment" / "residual_ot_phase_a"
OUT = ROOT / "outputs" / "bary4_experiment" / "residual_ot_followup"
ELL = 1.0
MAX_ITER = 8
N_CENTERS = 256
RADIUS = 1
EPS = 1e-12
BETAS = (1.0, 0.25)
INITS = ("mean", "max_anchor")


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def gather_nbhd(field: np.ndarray, ix, iy, iz, offsets: np.ndarray) -> np.ndarray:
    if field.ndim == 4:
        return np.stack(
            [
                field[:, ix + int(off[0]), iy + int(off[1]), iz + int(off[2])]
                for off in offsets
            ],
            axis=0,
        )
    return np.stack(
        [
            field[:, :, ix + int(off[0]), iy + int(off[1]), iz + int(off[2])]
            for off in offsets
        ],
        axis=1,
    )


def load_frame(path: Path) -> dict:
    pack = torch.load(path, map_location="cpu", weights_only=False)
    pks = []
    for p in pack["pks"]:
        t = p.float()
        if t.ndim == 5:
            t = t[0]
        pks.append(t)
    return {"pks": pks, "aw": pack["aw"].float(), "meta": pack["meta"]}


def pick_centers(aw: np.ndarray, radius: int, n: int) -> tuple[np.ndarray, dict]:
    x, y, z, _ = aw.shape
    mixed = aw.max(axis=-1) < 1.0 - 1e-3
    interior = np.zeros_like(mixed)
    interior[radius : x - radius, radius : y - radius, radius : z - radius] = True
    cand = np.argwhere(mixed & interior)
    n_use = min(n, int(cand.shape[0]))
    pick = cand[np.linspace(0, cand.shape[0] - 1, n_use).astype(np.int64)]
    return pick, {}


def _vec(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def e1_stats(dot, ds, a0_rms: float, tag: str) -> dict:
    d_ot = _vec(dot)
    d_s = _vec(ds)
    n_ot = float(np.linalg.norm(d_ot))
    n_s = float(np.linalg.norm(d_s))
    rms_ot = _rms(d_ot)
    rms_s = _rms(d_s)
    a0r = max(a0_rms, 1e-8)
    undetermined = n_ot < 1e-12 or n_s < 1e-12
    if undetermined:
        cos = None
        a_star = None
        e = None
        a_nonneg = None
        bucket = "undetermined"
    else:
        cos = float(np.dot(d_ot, d_s) / (n_ot * n_s))
        a_star = float(np.dot(d_ot, d_s) / (n_s * n_s))
        resid = d_ot - a_star * d_s
        e = float(np.linalg.norm(resid) / max(n_ot, 1e-12))
        a_nonneg = bool(a_star >= 0.0)
        if a_nonneg and e <= 0.1:
            bucket = "near_S_scale"
        elif e >= 0.3:
            bucket = "not_explained_by_S"
        else:
            bucket = "uncertain"
    return {
        "tag": tag,
        "rms_dOT": rms_ot,
        "rms_dS": rms_s,
        "rel_dOT_vs_A0": rms_ot / a0r,
        "rel_dS_vs_A0": rms_s / a0r,
        "cosine": cos,
        "a_star": a_star,
        "a_star_nonneg": a_nonneg,
        "e_rel": e,
        "undetermined": undetermined,
        "bucket": bucket,
        "n_ot": n_ot,
        "n_s": n_s,
    }


def solve_rd(vel, v0, aw, centers, offsets, beta, sd, init):
    j0 = center_slot_index(offsets)
    d = vel - v0[None]
    a0 = np.einsum("kcdhw,dhwk->cdhw", vel, aw)
    C = vel.shape[1]
    n = centers.shape[0]
    vot = np.zeros((C, n), dtype=np.float64)
    svec = np.zeros((C, n), dtype=np.float64)
    a0c = np.zeros((C, n), dtype=np.float64)
    J = np.zeros(n, dtype=np.float64)
    niter = np.zeros(n, dtype=np.int64)
    stable = np.zeros(n, dtype=np.bool_)
    for i, (ix, iy, iz) in enumerate(centers):
        ix, iy, iz = int(ix), int(iy), int(iz)
        ww = aw[ix, iy, iz]
        feat = gather_nbhd(d, ix, iy, iz, offsets)
        rec = fixed_support_barycenter(
            feat, ww, offsets, beta=beta, ell=ELL, scale=sd, max_iter=MAX_ITER, init=init
        )
        vot[:, i] = v0[:, ix, iy, iz] + rec["u_center"]
        d_nb = feat
        svec[:, i] = v0[:, ix, iy, iz] + np.tensordot(
            ww / max(ww.sum(), 1e-12), d_nb.mean(axis=1), axes=(0, 0)
        )
        a0c[:, i] = a0[:, ix, iy, iz]
        J[i] = rec["obj_final"]
        niter[i] = rec["n_iter"]
        stable[i] = rec["stable"]
    return {"vot": vot, "S": svec, "A0": a0c, "J": J, "n_iter": niter, "stable": stable}


def pick_4cube(centers: np.ndarray, shape, radius: int) -> np.ndarray:
    x, y, z = shape
    lo, hi = radius, (x - radius, y - radius, z - radius)
    # origin so origin+3 <= hi-1
    max_o = [hi[0] - 4, hi[1] - 4, hi[2] - 4]
    centroid = centers.mean(axis=0)
    best = None
    best_key = None
    for ox in range(lo, max_o[0] + 1):
        for oy in range(lo, max_o[1] + 1):
            for oz in range(lo, max_o[2] + 1):
                bc = np.array([ox + 1.5, oy + 1.5, oz + 1.5])
                dist = float(np.linalg.norm(bc - centroid))
                key = (dist, ox, oy, oz)
                if best_key is None or key < best_key:
                    best_key = key
                    xs, ys, zs = np.meshgrid(
                        np.arange(ox, ox + 4),
                        np.arange(oy, oy + 4),
                        np.arange(oz, oz + 4),
                        indexing="ij",
                    )
                    best = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
    return best, {"origin": list(best_key[1:]), "centroid_256": centroid.tolist(), "dist": best_key[0]}


def six_edges(block: np.ndarray):
    idx = {tuple(p.tolist()): i for i, p in enumerate(block)}
    edges = []
    for i, p in enumerate(block):
        for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            q = (int(p[0] + d[0]), int(p[1] + d[1]), int(p[2] + d[2]))
            if q in idx:
                edges.append((i, idx[q]))
    return edges


def center_changed_mask(d_ot_c: np.ndarray, a0_rms: float) -> np.ndarray:
    # d_ot_c [C,N]
    crms = np.sqrt(np.mean(d_ot_c * d_ot_c, axis=0))
    thr = max(1e-8, 1e-5 * a0_rms)
    return crms > thr, crms, thr


def plot_e1_maps(stem, centers, shape, crms_ot, crms_s, beta, init):
    vol_ot = np.zeros(shape)
    vol_s = np.zeros(shape)
    for (ix, iy, iz), a, b in zip(centers, crms_ot, crms_s):
        vol_ot[int(ix), int(iy), int(iz)] = a
        vol_s[int(ix), int(iy), int(iz)] = b
    midz = shape[2] // 2
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    ax[0].imshow(vol_ot[:, :, midz].T, origin="lower")
    ax[0].set_title(f"|ΔOT| z={midz} β={beta:g} {init}")
    ax[1].imshow(vol_s[:, :, midz].T, origin="lower")
    ax[1].set_title(f"|ΔS| z={midz}")
    fig.tight_layout()
    fig.savefig(OUT / f"e1_{stem}_b{beta:g}_{init}.png", dpi=110)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pts = sorted(FRAMES.glob("frame_step*_t*.pt"))
    offsets = neighborhood_offsets(RADIUS, dim=3)
    all_e1 = []
    all_e2 = []
    lines = ["# residual OT follow-up E1/E2", "", "- generation: not started", ""]

    for path in pts:
        fr = load_frame(path)
        pks = fr["pks"]
        meta = fr["meta"]
        vel = torch.stack([p.cpu() for p in pks], 0).numpy().astype(np.float64)
        aw = fr["aw"].cpu().numpy().astype(np.float64)
        pack_v0 = torch.load(PREV / f"v0_{path.stem}.pt", map_location="cpu", weights_only=False)
        v0 = pack_v0["v0"].numpy().astype(np.float64)
        if (PREV / f"centers_{path.stem}.npy").exists():
            centers = np.load(PREV / f"centers_{path.stem}.npy")
        else:
            centers, _ = pick_centers(aw, RADIUS, N_CENTERS)
        d = vel - v0[None]
        sd = max(_rms(d), 1e-8)
        a0_full = np.einsum("kcdhw,dhwk->cdhw", vel, aw)

        solved = {}
        for beta in BETAS:
            for init in INITS:
                solved[(beta, init)] = solve_rd(vel, v0, aw, centers, offsets, beta, sd, init)

        # replay check vs previous summary if present
        prev_sum = json.loads((PREV / "summary.json").read_text())
        prev_fr = next(x for x in prev_sum["frames"] if x["file"] == path.name)

        np.savez_compressed(
            OUT / f"per_center_{path.stem}.npz",
            centers=centers,
            A0=solved[(1.0, "mean")]["A0"],
            **{f"vot_b{b:g}_{ini}": solved[(b, ini)]["vot"] for b in BETAS for ini in INITS},
            **{f"S_b{b:g}_{ini}": solved[(b, ini)]["S"] for b in BETAS for ini in INITS},
            **{f"J_b{b:g}_{ini}": solved[(b, ini)]["J"] for b in BETAS for ini in INITS},
            s_d=np.array([sd]),
        )

        a0c = solved[(1.0, "mean")]["A0"]
        a0_rms = _rms(a0c)
        lines.append(f"## {path.name} t={meta['t']} s_d={sd} A0_rms={a0_rms} n={centers.shape[0]}")

        replay = {}
        for beta in BETAS:
            for init in INITS:
                row = next(
                    r
                    for r in prev_fr["matrix"]
                    if r["group"] == "Rd" and abs(r["beta"] - beta) < 1e-9 and r["init"] == init
                )
                rec = solved[(beta, init)]
                dot = rec["vot"] - rec["A0"]
                rel = _rms(dot) / max(a0_rms, 1e-8)
                replay[f"Rd_b{beta:g}_{init}_rel_a0"] = {
                    "this": rel,
                    "prev": row["rel_a0"],
                    "abs_diff": abs(rel - row["rel_a0"]),
                }
        (OUT / f"replay_{path.stem}.json").write_text(json.dumps(replay, indent=2))

        # E1 including min-J rule
        for beta in BETAS:
            J_m = solved[(beta, "mean")]["J"]
            J_a = solved[(beta, "max_anchor")]["J"]
            relJ = np.abs(J_m - J_a) / np.maximum(np.maximum(np.abs(J_m), np.abs(J_a)), 1e-12)
            pick_mean = (J_m < J_a) | ((relJ <= 1e-6) & ~(J_a < J_m))
            # lower J; tie -> mean
            pick_mean = np.where(relJ <= 1e-6, True, J_m <= J_a)
            vot_sel = np.where(pick_mean[None, :], solved[(beta, "mean")]["vot"], solved[(beta, "max_anchor")]["vot"])
            S_ref = solved[(beta, "mean")]["S"]
            packs = {ini: solved[(beta, ini)] for ini in INITS}
            packs["minJ"] = {
                "vot": vot_sel,
                "S": S_ref,
                "A0": a0c,
                "pick_mean": pick_mean,
                "frac_mean": float(pick_mean.mean()),
            }
            for ini, rec in packs.items():
                dOT = rec["vot"] - rec["A0"]
                dS = rec["S"] - rec["A0"]
                st = e1_stats(dOT, dS, a0_rms, f"{path.stem}_b{beta:g}_{ini}")
                ch, crms, thr = center_changed_mask(dOT, a0_rms)
                st.update(
                    {
                        "frame": path.name,
                        "t": meta["t"],
                        "beta": beta,
                        "init": ini,
                        "n_changed": int(ch.sum()),
                        "frac_changed": float(ch.mean()),
                        "thr": thr,
                        "changed_crms_mean": float(crms[ch].mean()) if ch.any() else 0.0,
                    }
                )
                if ch.any() and ch.sum() >= 2:
                    st_sub = e1_stats(dOT[:, ch], dS[:, ch], a0_rms, st["tag"] + "_changed")
                    st["changed_subset"] = {
                        "cosine": st_sub["cosine"],
                        "a_star": st_sub["a_star"],
                        "e_rel": st_sub["e_rel"],
                        "bucket": st_sub["bucket"],
                        "a_star_nonneg": st_sub["a_star_nonneg"],
                    }
                else:
                    st["changed_subset"] = None
                all_e1.append(st)
                plot_e1_maps(path.stem, centers, aw.shape[:3], crms, np.sqrt(np.mean(dS * dS, axis=0)), beta, ini)
                lines.append(
                    f"- E1 Rd β={beta:g} init={ini} bucket={st['bucket']} "
                    f"cos={st['cosine']} a*={st['a_star']} e={st['e_rel']} "
                    f"rel_dOT={st['rel_dOT_vs_A0']} frac_changed={st['frac_changed']}"
                )

            # E2 pairing
            d_mean = packs["mean"]["vot"] - a0c
            d_anc = packs["max_anchor"]["vot"] - a0c
            d_out = packs["max_anchor"]["vot"] - packs["mean"]["vot"]
            out_rms = np.sqrt(np.mean(d_out * d_out, axis=0))
            mix_res = []
            for i, (ix, iy, iz) in enumerate(centers):
                ix, iy, iz = int(ix), int(iy), int(iz)
                db = np.tensordot(aw[ix, iy, iz], d[:, :, ix, iy, iz], axes=(0, 0))
                mix_res.append(_rms(d[:, :, ix, iy, iz] - db[None]))
            mix_res = np.asarray(mix_res)
            rel_out_res = out_rms / np.maximum(mix_res, 1e-8)
            ch_out, _, _ = center_changed_mask(d_out, a0_rms)
            closeJ = relJ <= 1e-3
            n_close = int(closeJ.sum())
            n_close_diff = int((closeJ & ch_out).sum())
            e2 = {
                "frame": path.name,
                "t": meta["t"],
                "beta": beta,
                "J_mean_median": float(np.median(J_m)),
                "J_anc_median": float(np.median(J_a)),
                "relJ_median": float(np.median(relJ)),
                "relJ_p95": float(np.percentile(relJ, 95)),
                "relJ_max": float(relJ.max()),
                "out_rms_median": float(np.median(out_rms)),
                "out_rms_p95": float(np.percentile(out_rms, 95)),
                "out_rms_max": float(out_rms.max()),
                "rel_out_vs_mixres_median": float(np.median(rel_out_res)),
                "frac_stable_mean": float(solved[(beta, "mean")]["stable"].mean()),
                "frac_stable_anc": float(solved[(beta, "max_anchor")]["stable"].mean()),
                "niter_mean_median": float(np.median(solved[(beta, "mean")]["n_iter"])),
                "niter_anc_median": float(np.median(solved[(beta, "max_anchor")]["n_iter"])),
                "n_relJ_le_1e-3": n_close,
                "n_relJ_le_1e-3_and_changed_out": n_close_diff,
                "minJ_frac_mean": float(packs["minJ"]["frac_mean"]),
                "minJ_frac_anc": float(1.0 - packs["minJ"]["frac_mean"]),
            }
            all_e2.append(e2)
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            ax.scatter(relJ, out_rms, s=8, alpha=0.5)
            ax.set_xlabel("|ΔJ|/max|J|")
            ax.set_ylabel("||v_mean-v_anc|| RMS")
            ax.set_title(f"{path.stem} β={beta:g}")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(OUT / f"e2_scatter_{path.stem}_b{beta:g}.png", dpi=110)
            plt.close(fig)
            lines.append(
                f"- E2 β={beta:g} relJ med/p95/max={e2['relJ_median']:.4g}/{e2['relJ_p95']:.4g}/{e2['relJ_max']:.4g} "
                f"outRMS med/p95/max={e2['out_rms_median']:.4g}/{e2['out_rms_p95']:.4g}/{e2['out_rms_max']:.4g} "
                f"closeJ={n_close} closeJ&Δout={n_close_diff} minJ_mean_frac={e2['minJ_frac_mean']:.3f}"
            )

        # 4x4x4 block
        block, bmeta = pick_4cube(centers, aw.shape[:3], RADIUS)
        np.save(OUT / f"block_{path.stem}.npy", block)
        bmeta["n"] = int(block.shape[0])
        edges = six_edges(block)
        for beta in BETAS:
            bsol = {}
            for init in INITS:
                bsol[init] = solve_rd(vel, v0, aw, block, offsets, beta, sd, init)
            Jm, Ja = bsol["mean"]["J"], bsol["max_anchor"]["J"]
            relJb = np.abs(Jm - Ja) / np.maximum(np.maximum(np.abs(Jm), np.abs(Ja)), 1e-12)
            pick = np.where(relJb <= 1e-6, True, Jm <= Ja)
            labels = {"mean": np.ones(64, dtype=bool), "max_anchor": np.zeros(64, dtype=bool), "minJ": pick}
            vot = {
                "mean": bsol["mean"]["vot"],
                "max_anchor": bsol["max_anchor"]["vot"],
                "minJ": np.where(pick[None, :], bsol["mean"]["vot"], bsol["max_anchor"]["vot"]),
            }
            edge_rep = {}
            for name, lab in labels.items():
                switch = []
                stay = []
                dV = []
                for i, j in edges:
                    dv = _rms(vot[name][:, i] - vot[name][:, j])
                    dV.append(dv)
                    if bool(lab[i]) != bool(lab[j]):
                        switch.append(dv)
                    else:
                        stay.append(dv)
                edge_rep[name] = {
                    "n_switch": int(len(switch)),
                    "n_stay": int(len(stay)),
                    "dV_switch_mean": float(np.mean(switch) if switch else 0.0),
                    "dV_stay_mean": float(np.mean(stay) if stay else 0.0),
                    "dV_all_mean": float(np.mean(dV)),
                }
            (OUT / f"block_e2_{path.stem}_b{beta:g}.json").write_text(
                json.dumps({"block": bmeta, "edges": edge_rep, "minJ_frac_mean": float(pick.mean())}, indent=2)
            )
            # spatial label figure on z-mid of block
            origin = np.array(bmeta["origin"])
            lab3 = np.zeros((4, 4, 4))
            d3 = np.zeros((4, 4, 4))
            for i, p in enumerate(block):
                loc = (p - origin).astype(int)
                lab3[tuple(loc)] = 1.0 if pick[i] else 0.0
                if i + 1 < 64:
                    pass
            fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
            sl = origin[2]  # not slice index
            # show z=1 within block
            ax[0].imshow(lab3[:, :, 1].T, origin="lower", vmin=0, vmax=1)
            ax[0].set_title(f"minJ mean=1 anc=0 β={beta:g}")
            jump = np.zeros((4, 4))
            for x in range(4):
                for y in range(4):
                    i = np.where((block == (origin[0] + x, origin[1] + y, origin[2] + 1)).all(1))[0][0]
                    j = np.where((block == (origin[0] + min(x + 1, 3), origin[1] + y, origin[2] + 1)).all(1))[0][0]
                    jump[x, y] = _rms(vot["minJ"][:, i] - vot["minJ"][:, j])
            ax[1].imshow(jump.T, origin="lower")
            ax[1].set_title("|ΔOT| x-neighbor z1")
            fig.tight_layout()
            fig.savefig(OUT / f"block_select_{path.stem}_b{beta:g}.png", dpi=110)
            plt.close(fig)
            lines.append(
                f"- block β={beta:g} origin={bmeta['origin']} minJ_mean_frac={float(pick.mean()):.3f} "
                f"minJ switch/stay dV={edge_rep['minJ']['dV_switch_mean']:.4g}/{edge_rep['minJ']['dV_stay_mean']:.4g} "
                f"mean-init stay dV={edge_rep['mean']['dV_stay_mean']:.4g} "
                f"n_switch={edge_rep['minJ']['n_switch']}"
            )
        lines.append(f"- replay rel_a0 diffs: { {k: v['abs_diff'] for k,v in replay.items()} }")
        lines.append("")

    (OUT / "e1.json").write_text(json.dumps(all_e1, indent=2, default=float))
    (OUT / "e2.json").write_text(json.dumps(all_e2, indent=2, default=float))
    with open(OUT / "e1.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_e1[0].keys()))
        w.writeheader()
        for r in all_e1:
            row = dict(r)
            row["changed_subset"] = json.dumps(row["changed_subset"])
            w.writerow(row)
    with open(OUT / "e2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_e2[0].keys()))
        w.writeheader()
        w.writerows(all_e2)

    # judgment bullets from buckets
    late = [r for r in all_e1 if r["init"] != "minJ" and float(r["t"]) < 0.99]
    buckets = {r["bucket"] for r in all_e1 if r["init"] == "mean"}
    lines.append("## stop-rule facts")
    lines.append(f"- E1 buckets (all Rd groups): {sorted({r['bucket'] for r in all_e1})}")
    lines.append(f"- non-t=1 mean-init buckets: {sorted({r['bucket'] for r in late if r['init']=='mean'})}")
    (OUT / "result.md").write_text("\n".join(lines) + "\n")
    print((OUT / "result.md").read_text())


if __name__ == "__main__":
    main()
