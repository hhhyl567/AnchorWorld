#!/usr/bin/env python3
"""Run 【OT 特性】 BB vs OB multicase matrix (handbook 2026-10-18)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "outputs/bary4_experiment/ot_multicase_v1"
PY = "/opt/conda/envs/smw/bin/python"

# After city_desert seed2025 reuse verification:
ORDER = [
    ("town_farmland", 2025),
    ("snow_city", 2025),
    ("rock_desert", 2025),
    ("city_desert", 314),
    ("town_farmland", 314),
    ("snow_city", 314),
    ("rock_desert", 314),
]


def _load_manifest() -> dict:
    return json.loads((EXP / "manifest.json").read_text(encoding="utf-8"))


def _status_path() -> Path:
    return EXP / "status.json"


def _load_status() -> dict:
    p = _status_path()
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _save_status(st: dict) -> None:
    _status_path().write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n")


def _run_name(case: str, method: str, seed: int) -> str:
    return f"aw_otmulti_{case}_{method}_seed{seed}"


def _verify_reuse() -> dict:
    """Confirm city_desert seed2025 A/B match BB/OB protocol."""
    out = {"ok": True, "checks": []}
    pairs = [
        ("bb", ROOT / "outputs/aw_bary4_stage_a_seed2025"),
        ("ob", ROOT / "outputs/aw_bary4_stage_b_seed2025"),
    ]
    ss_hashes = []
    for method, run in pairs:
        cfg = json.loads((run / "config.json").read_text())
        m = cfg["morphing"]
        sn = json.loads((run / "debug/ss_noise.json").read_text())
        sp = json.loads((run / "debug/stage_plan.json").read_text())
        want_ss = "blend_center" if method == "bb" else "ot"
        checks = {
            "run": run.name,
            "method": method,
            "ply": (run / "gaussians_scene.ply").is_file(),
            "ss_fusion": sp.get("ss_cond_fusion") == want_ss,
            "slat_fusion": sp.get("slat_cond_fusion") == "blend_center",
            "slat_coord_noise": bool(sp.get("slat_coord_noise")),
            "seed": m.get("seed") == 2025,
            "screen_unchanged": sn.get("screen_changed") is False,
            "ss_noise_sha": sn.get("sha256"),
        }
        ss_hashes.append(sn.get("sha256"))
        ok = all(
            [
                checks["ply"],
                checks["ss_fusion"],
                checks["slat_fusion"],
                checks["slat_coord_noise"],
                checks["seed"],
                checks["screen_unchanged"],
            ]
        )
        checks["ok"] = ok
        out["checks"].append(checks)
        out["ok"] = out["ok"] and ok
    out["ss_noise_sha"] = ss_hashes[0] if ss_hashes else None
    out["same_ss_init_noise"] = len(set(ss_hashes)) == 1 and bool(ss_hashes[0])
    out["ok"] = out["ok"] and bool(out["same_ss_init_noise"])
    (EXP / "reuse_city_desert_seed2025.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def _parse_log(text: str) -> dict:
    def _m(pat, cast=str):
        m = re.search(pat, text)
        return cast(m.group(1)) if m else None

    return {
        "ss_fusion": _m(r"stage ss_cond_fusion=(\S+)"),
        "slat_fusion": _m(r"slat_cond_fusion=(\S+)"),
        "ss_noise_sha": _m(r"\[ss\] noise sha256=([0-9a-f]+)"),
        "screen_changed": _m(r"screen_changed=(True|False)", lambda s: s == "True"),
        "slat_field_sha": _m(r"field_sha256=([0-9a-f]+)"),
        "slat_noise_seed": _m(r"\[slat\] coord_noise seed=(\d+)", int),
        "ot_iters": _m(r"spatial_ot.*?iterations=(\d+)", int),
        "ot_obj0": _m(r"objective=([0-9.]+)->", float),
        "ot_obj1": _m(r"objective=[0-9.]+->([0-9.]+)", float),
        "total_s": _m(r"total elapsed: ([0-9.]+)s", float),
        "coords_n": _m(r"SS done: coords=(\d+)", int) or _m(r"reuse SS coords N=(\d+)", int),
    }


def _audit_pair(case: str, seed: int) -> dict:
    """Post-pair audit: shared SS init noise; SLAT field sha; intersection noise."""
    import torch

    bb = ROOT / "outputs" / _run_name(case, "bb", seed)
    ob = ROOT / "outputs" / _run_name(case, "ob", seed)
    audit = {"case": case, "seed": seed}
    for method, run in (("bb", bb), ("ob", ob)):
        log = (EXP / "logs" / f"{run.name}.log")
        text = log.read_text(errors="replace") if log.is_file() else ""
        audit[method] = _parse_log(text)
        sn = run / "debug/ss_noise.json"
        if sn.is_file():
            audit[method]["ss_noise_file"] = json.loads(sn.read_text())
        sp = run / "debug/stage_plan.json"
        if sp.is_file():
            audit[method]["stage_plan"] = json.loads(sp.read_text())
    # SS init noise should match between BB and OB
    sha_bb = (audit.get("bb") or {}).get("ss_noise_sha") or (
        (audit.get("bb") or {}).get("ss_noise_file") or {}
    ).get("sha256")
    sha_ob = (audit.get("ob") or {}).get("ss_noise_sha") or (
        (audit.get("ob") or {}).get("ss_noise_file") or {}
    ).get("sha256")
    audit["same_ss_init_noise"] = bool(sha_bb and sha_bb == sha_ob)
    # SLAT field sha identical; intersection feats equal
    nb = bb / "cache/slat_init_noise.pt"
    no = ob / "cache/slat_init_noise.pt"
    if nb.is_file() and no.is_file():
        tb = torch.load(nb, map_location="cpu", weights_only=True)
        to = torch.load(no, map_location="cpu", weights_only=True)
        cb, fb = tb["coords"].int(), tb["feats"]
        co, fo = to["coords"].int(), to["feats"]
        # map OB coords -> feats
        key = lambda c: (int(c[0]), int(c[1]), int(c[2]), int(c[3]))
        mop = {key(c): fo[i] for i, c in enumerate(co)}
        inter = 0
        equal = 0
        for i, c in enumerate(cb):
            k = key(c)
            if k in mop:
                inter += 1
                if torch.equal(fb[i], mop[k]):
                    equal += 1
        audit["slat_intersection_n"] = inter
        audit["slat_intersection_equal"] = equal
        audit["slat_intersection_ok"] = inter > 0 and equal == inter
        audit["slat_field_sha_bb"] = (audit.get("bb") or {}).get("slat_field_sha")
        audit["slat_field_sha_ob"] = (audit.get("ob") or {}).get("slat_field_sha")
        audit["same_slat_field"] = audit["slat_field_sha_bb"] == audit["slat_field_sha_ob"]
    # OB must not use OT on SLAT
    audit["ob_slat_is_blend"] = (audit.get("ob") or {}).get("slat_fusion") == "blend_center"
    audit["bb_both_blend"] = (
        (audit.get("bb") or {}).get("ss_fusion") == "blend_center"
        and (audit.get("bb") or {}).get("slat_fusion") == "blend_center"
    )
    audit["ok"] = bool(
        audit.get("same_ss_init_noise")
        and audit.get("slat_intersection_ok")
        and audit.get("same_slat_field")
        and audit.get("ob_slat_is_blend")
        and audit.get("bb_both_blend")
    )
    path = EXP / "audits" / f"{case}_seed{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    return audit


def _run_one(case: str, method: str, seed: int, status: dict) -> None:
    name = _run_name(case, method, seed)
    out = ROOT / "outputs" / name
    cfg = ROOT / "configs" / f"{name}.json"
    log_dir = EXP / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{name}.log"

    if status.get(name) == "reuse":
        print(f"[skip reuse] {name}")
        return
    if out.is_dir() and (out / "gaussians_scene.ply").is_file():
        print(f"[skip exists] {name}")
        status[name] = "done"
        _save_status(status)
        return
    if out.exists():
        # incomplete — remove to avoid partial confusion
        import shutil

        shutil.rmtree(out)

    cmd = [PY, "-m", "pipeline.build_anchorworld", str(cfg), str(out), f"--seed={seed}"]
    print(f"[run] {' '.join(cmd)}", flush=True)
    status[name] = "running"
    _save_status(status)
    t0 = time.perf_counter()
    with log.open("w") as f:
        f.write(f"# cmd: {' '.join(cmd)}\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - t0
    ok = proc.returncode == 0 and (out / "gaussians_scene.ply").is_file()
    status[name] = "done" if ok else "failed"
    status[f"{name}__elapsed_s"] = round(elapsed, 1)
    status[f"{name}__returncode"] = proc.returncode
    _save_status(status)
    if not ok:
        raise SystemExit(f"FAILED {name} rc={proc.returncode} see {log}")
    print(f"[done] {name} in {elapsed:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-verify", action="store_true")
    ap.add_argument("--from-case", default="", help="resume from case name in ORDER")
    ap.add_argument("--max-pairs", type=int, default=0, help="limit pairs (0=all)")
    args = ap.parse_args()

    EXP.mkdir(parents=True, exist_ok=True)
    man = _load_manifest()
    status = _load_status()
    # ensure reuse flags present
    for j in man["jobs"]:
        if j.get("reuse_from") and status.get(j["run"]) != "done":
            status[j["run"]] = "reuse"
    _save_status(status)

    ver = _verify_reuse()
    print("[verify reuse]", json.dumps(ver, ensure_ascii=False))
    if not ver["ok"]:
        raise SystemExit("city_desert seed2025 reuse verification failed")
    if args.only_verify:
        return

    order = list(ORDER)
    if args.from_case:
        order = [x for x in order if x[0] == args.from_case] + [
            x for x in order if x[0] != args.from_case and order.index(x) > next(
                i for i, y in enumerate(ORDER) if y[0] == args.from_case
            )
        ]
        # simpler: skip until from_case
        seen = False
        filtered = []
        for c, s in ORDER:
            if c == args.from_case and not seen:
                seen = True
            if seen:
                filtered.append((c, s))
        order = filtered

    n_pairs = 0
    for case, seed in order:
        if args.max_pairs and n_pairs >= args.max_pairs:
            break
        for method in ("bb", "ob"):
            _run_one(case, method, seed, status)
        audit = _audit_pair(case, seed)
        print(f"[audit] {case} seed{seed} ok={audit.get('ok')}", flush=True)
        if not audit.get("ok"):
            raise SystemExit(f"pair audit failed for {case} seed{seed}: {audit}")
        n_pairs += 1
        (EXP / "progress.md").write_text(
            f"# ot_multicase_v1 progress\n\nlast_pair: {case} seed{seed}\n"
            f"pairs_done_this_session: {n_pairs}\n",
            encoding="utf-8",
        )

    print("[all requested pairs finished]")


if __name__ == "__main__":
    main()
