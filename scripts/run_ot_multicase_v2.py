#!/usr/bin/env python3
"""【OT 特性】高差异四角 BB vs OB（ot_multicase_v2_diverse）。"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "outputs/bary4_experiment/ot_multicase_v2_diverse"
PY = "/opt/conda/envs/smw/bin/python"
CFG_BB = ROOT / "configs/aw_otmulti_town_farmland_bb_seed2025.json"
CFG_OB = ROOT / "configs/aw_otmulti_town_farmland_ob_seed2025.json"

# Fixed ply x/z boxes (world_y_up). Same for every case. Width 0.96.
# Tuned on the v1 5×5 lattice: P0≈(0.15,-0.05), P1≈(2.00,-0.20),
# P2≈(0.15,-1.95), P3≈(1.95,-1.95).
def _box(cx: float, cz: float, w: float = 0.96) -> list[float]:
    h = w / 2
    return [round(cx - h, 4), round(cx + h, 4), round(cz - h, 4), round(cz + h, 4)]


ROIS = [
    ("p0", "P0 核心", _box(0.15, -0.05)),
    ("p1", "P1 核心", _box(2.00, -0.20)),
    ("p2", "P2 核心", _box(0.15, -1.95)),
    ("p3", "P3 核心", _box(1.95, -1.95)),
    ("mid_p0p1", "P0–P1 中点", _box(1.075, -0.125)),
    ("mid_p0p2", "P0–P2 中点", _box(0.15, -1.00)),
    ("mid_p1p3", "P1–P3 中点", _box(1.975, -1.075)),
    ("mid_p2p3", "P2–P3 中点", _box(1.05, -1.95)),
    ("center", "世界中心", _box(1.10, -1.10)),
]

CASES = {
    "city_snow_desert_jungle": {
        "thin_ids": ["snow_sheet"],
        "thin_note": "仅平坦雪原 snow_sheet；沙丘有低起伏，不套 thin_ground。",
        "anchors": [
            ("dense_city", [0, 0], "A dense modern city downtown in bright daytime viewed from high above, dense clusters of tall gray and white skyscrapers and high-rise towers, glass and concrete city blocks and streets, bright clear daylight, wide aerial urban terrain map"),
            ("snow_sheet", [4, 0], "A perfectly flat white snow plain viewed straight down from above, smooth uniform snow surface hugging the ground like a table, a few small ice rocks only, cold white aerial terrain texture, wide horizontal ground sheet, aerial satellite terrain map"),
            ("dune_desert", [0, 4], "A golden sandy desert with low dunes viewed straight down from above, warm gold sand ridges hugging the ground, bright clear daylight, arid dune terrain, wide aerial terrain map"),
            ("tropic_jungle", [4, 4], "A dense tropical jungle viewed straight down from above, thick green canopy, broadleaf trees and undergrowth covering the ground, bright clear daylight, lush rainforest terrain, wide aerial terrain map"),
        ],
    },
    "industrial_canyon_forest_salt": {
        "thin_ids": ["salt_flat"],
        "thin_note": "仅白色干盐滩 salt_flat；峡谷与针叶林不套 thin_ground。",
        "anchors": [
            ("industrial_yard", [0, 0], "A gray industrial district viewed from high above, large factory halls, warehouses and paved roads, dense industrial blocks, bright clear daylight, wide aerial industrial terrain map"),
            ("red_canyon", [4, 0], "A red sandstone canyon terrain viewed straight down from above, layered red rock walls and canyon floor connected to the ground, moderate local relief, bright clear daylight, wide aerial canyon terrain map"),
            ("pine_stand", [0, 4], "A deep green conifer forest viewed straight down from above, dense pine and fir canopies covering the ground, bright clear daylight, boreal woodland terrain, wide aerial terrain map"),
            ("salt_flat", [4, 4], "A white dry salt flat viewed straight down from above, smooth pale salt crust hugging the ground like a table, sparse salt-crust texture only, bright clear daylight, wide horizontal ground sheet, aerial satellite terrain map"),
        ],
    },
    "oldtown_basalt_fields_alpine": {
        "thin_ids": [],
        "thin_note": "四角都不是贴地薄板：老城、玄武岩荒地、梯田、雪岩高地均不套 thin_ground。",
        "anchors": [
            ("oldtown_tile", [0, 0], "An old town of stone buildings with red tile roofs viewed from high above, dense masonry blocks, narrow streets and small squares, bright clear daylight, wide aerial historic town terrain map"),
            ("basalt_waste", [4, 0], "A black basalt wasteland viewed straight down from above, dark volcanic rock ground and barren stone, sparse scrub only, bright clear daylight, wide aerial rocky terrain map"),
            ("terrace_fields", [0, 4], "Bright green terraced fields viewed straight down from above, stepped crop terraces connected to the ground, bright clear daylight, layered farmland terrain, wide aerial terrain map"),
            ("alpine_snowrock", [4, 4], "A snow-covered rocky highland viewed straight down from above, white snow over exposed rock, moderate local relief, bright clear daylight, alpine terrain, wide aerial terrain map"),
        ],
    },
    "ruins_dunes_swamp_ice": {
        "thin_ids": ["ice_plain"],
        "thin_note": "仅淡蓝冰雪平原 ice_plain；沙丘与浅水沼泽不套 thin_ground。",
        "anchors": [
            ("stone_ruins", [0, 0], "Pale stone ruins viewed from high above, broken walls, collapsed masonry and open stone plazas on the ground, bright clear daylight, wide aerial ruin terrain map"),
            ("orange_dunes", [4, 0], "Orange sand dunes viewed straight down from above, warm orange dune ridges hugging the ground, bright clear daylight, arid dune terrain, wide aerial terrain map"),
            ("swamp_wet", [0, 4], "A dark green swamp wetland viewed straight down from above, dense wetland vegetation and shallow water channels on the ground, no river network, bright clear daylight, wide aerial marsh terrain map"),
            ("ice_plain", [4, 4], "A pale blue ice and snow plain viewed straight down from above, smooth icy ground sheet hugging the ground like a table, bright clear daylight, wide horizontal frozen terrain, aerial satellite terrain map"),
        ],
    },
}

ORDER = [(c, s) for s in (2025, 314) for c in CASES]


def _run_name(case: str, method: str, seed: int) -> str:
    return f"aw_otdiverse_{case}_{method}_seed{seed}"


def prepare() -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    bb0 = json.loads(CFG_BB.read_text())
    ob0 = json.loads(CFG_OB.read_text())
    jobs = []
    prompts = {}
    for case, spec in CASES.items():
        prompts[case] = []
        anchors = []
        for aid, pos, prompt in spec["anchors"]:
            anchors.append({"id": aid, "position": pos, "label": aid, "prompt": prompt})
            prompts[case].append({"id": aid, "position": pos, "prompt": prompt, "thin_ground": aid in spec["thin_ids"]})
        for seed in (2025, 314):
            for method, tmpl0 in (("bb", bb0), ("ob", ob0)):
                cfg = deepcopy(tmpl0)
                name = _run_name(case, method, seed)
                cfg["name"] = name
                cfg["anchors"] = deepcopy(anchors)
                m = cfg["morphing"]
                m["seed"] = seed
                thin = dict(m.get("thin_ground") or {})
                thin["anchor_ids"] = list(spec["thin_ids"])
                m["thin_ground"] = thin
                path = ROOT / "configs" / f"{name}.json"
                path.write_text(json.dumps(cfg, indent=2) + "\n")
                jobs.append({
                    "case": case,
                    "method": method,
                    "seed": seed,
                    "slat_noise_seed": seed + 1,
                    "run": name,
                    "config": f"configs/{name}.json",
                    "thin_ground_ids": spec["thin_ids"],
                    "thin_note": spec["thin_note"],
                    "status": "pending",
                    "anchor_prior": "未单独验证先验",
                })
    code_files = [
        "core/anchorworld/world_multidiffusion.py",
        "core/anchorworld/stage_cond.py",
        "core/ot_cond_fusion.py",
        "pipeline/build_anchorworld.py",
    ]
    manifest = {
        "experiment": "ot_multicase_v2_diverse",
        "tag": "【OT 特性】",
        "methods": {"bb": "SS blend_center + SLAT blend_center", "ob": "SS token OT λ=0 + SLAT blend_center"},
        "copied_from": [str(CFG_BB.relative_to(ROOT)), str(CFG_OB.relative_to(ROOT))],
        "rois": [{"id": i, "label": lab, "xz": box} for i, lab, box in ROIS],
        "roi_note": "跑前固定。ply world_y_up 的 x/z，宽 0.96。四角核心、四条邻边中点、世界中心。相机：render_tile_previews world_y_up res=640 kernel=0.1 fov=40。",
        "code_sha256": {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in code_files},
        "jobs": jobs,
    }
    (EXP / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (EXP / "prompts.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n")
    (EXP / "rois.json").write_text(json.dumps(manifest["rois"], indent=2, ensure_ascii=False) + "\n")
    st = {j["run"]: "pending" for j in jobs}
    (EXP / "status.json").write_text(json.dumps(st, indent=2) + "\n")
    print(f"prepared {len(jobs)} configs")


def _status() -> dict:
    p = EXP / "status.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def _save_status(st: dict) -> None:
    (EXP / "status.json").write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n")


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
        "ot_iters": _m(r"iterations=(\d+)", int),
        "total_s": _m(r"total elapsed: ([0-9.]+)s", float),
    }


def _render(out: Path) -> None:
    ply = out / "gaussians_scene.ply"
    if not ply.is_file():
        raise SystemExit(f"missing ply {ply}")
    top = out / "previews" / "gaussians_scene_top.png"
    obl = out / "previews" / "gaussians_scene_oblique.png"
    side = out / "previews" / "gaussians_scene_side.png"
    if top.is_file() and obl.is_file() and side.is_file():
        return
    cmd = [
        PY, str(ROOT / "scripts/render_tile_previews.py"),
        f"--ply={ply}", f"--out={out / 'previews'}",
        "--res=640", "--views=top,oblique,side", "--world_y_up=True",
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def _audit_pair(case: str, seed: int) -> dict:
    import torch

    bb = ROOT / "outputs" / _run_name(case, "bb", seed)
    ob = ROOT / "outputs" / _run_name(case, "ob", seed)
    audit = {"case": case, "seed": seed}
    for method, run in (("bb", bb), ("ob", ob)):
        log = EXP / "logs" / f"{run.name}.log"
        text = log.read_text(errors="replace") if log.is_file() else ""
        parsed = _parse_log(text)
        sn = run / "debug/ss_noise.json"
        if sn.is_file():
            parsed["ss_noise_file"] = json.loads(sn.read_text())
            parsed["ss_noise_sha"] = parsed["ss_noise_sha"] or parsed["ss_noise_file"].get("sha256")
            parsed["screen_changed"] = parsed["ss_noise_file"].get("screen_changed")
        sp = run / "debug/stage_plan.json"
        if sp.is_file():
            plan = json.loads(sp.read_text())
            parsed["ss_fusion"] = parsed["ss_fusion"] or plan.get("ss_cond_fusion")
            parsed["slat_fusion"] = parsed["slat_fusion"] or plan.get("slat_cond_fusion")
        audit[method] = parsed
    audit["same_ss_init_noise"] = bool(
        audit["bb"].get("ss_noise_sha") and audit["bb"].get("ss_noise_sha") == audit["ob"].get("ss_noise_sha")
    )
    nb, no = bb / "cache/slat_init_noise.pt", ob / "cache/slat_init_noise.pt"
    if nb.is_file() and no.is_file():
        tb = torch.load(nb, map_location="cpu", weights_only=True)
        to = torch.load(no, map_location="cpu", weights_only=True)
        key = lambda c: (int(c[0]), int(c[1]), int(c[2]), int(c[3]))
        mop = {key(c): to["feats"][i] for i, c in enumerate(to["coords"].int())}
        inter = equal = 0
        for i, c in enumerate(tb["coords"].int()):
            k = key(c)
            if k in mop:
                inter += 1
                if torch.equal(tb["feats"][i], mop[k]):
                    equal += 1
        audit["slat_intersection_n"] = inter
        audit["slat_intersection_equal"] = equal
        audit["slat_intersection_ok"] = inter > 0 and equal == inter
        audit["same_slat_field"] = audit["bb"].get("slat_field_sha") == audit["ob"].get("slat_field_sha") and bool(audit["bb"].get("slat_field_sha"))
    audit["bb_both_blend"] = audit["bb"].get("ss_fusion") == "blend_center" and audit["bb"].get("slat_fusion") == "blend_center"
    audit["ob_ss_ot_slat_blend"] = audit["ob"].get("ss_fusion") == "ot" and audit["ob"].get("slat_fusion") == "blend_center"
    audit["rendered"] = all(
        (run / "previews" / f"gaussians_scene_{v}.png").is_file()
        for run in (bb, ob) for v in ("top", "oblique", "side")
    )
    audit["ok"] = bool(
        audit.get("same_ss_init_noise")
        and audit.get("slat_intersection_ok")
        and audit.get("same_slat_field")
        and audit.get("bb_both_blend")
        and audit.get("ob_ss_ot_slat_blend")
        and audit.get("rendered")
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
    if out.is_dir() and (out / "gaussians_scene.ply").is_file():
        print(f"[skip exists] {name}", flush=True)
    else:
        if out.exists():
            shutil.rmtree(out)
        cmd = [PY, "-m", "pipeline.build_anchorworld", str(cfg), str(out), f"--seed={seed}"]
        print(f"[run] {' '.join(cmd)}", flush=True)
        status[name] = "running"
        _save_status(status)
        t0 = time.perf_counter()
        with log.open("w") as f:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
        status[f"{name}__elapsed_s"] = round(time.perf_counter() - t0, 1)
        status[f"{name}__returncode"] = proc.returncode
        if proc.returncode != 0 or not (out / "gaussians_scene.ply").is_file():
            status[name] = "failed"
            _save_status(status)
            raise SystemExit(f"FAILED {name} rc={proc.returncode}")
        status[name] = "generated"
        _save_status(status)
    _render(out)
    status[name] = "rendered"
    _save_status(status)
    print(f"[rendered] {name}", flush=True)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    if not (EXP / "manifest.json").is_file():
        prepare()
    if args.prepare_only:
        return
    status = _status()
    for case, seed in ORDER:
        for method in ("bb", "ob"):
            _run_one(case, method, seed, status)
        audit = _audit_pair(case, seed)
        print(f"[audit] {case} seed{seed} ok={audit.get('ok')}", flush=True)
        if not audit.get("ok"):
            raise SystemExit(f"pair audit failed {case} seed{seed}")
        for method in ("bb", "ob"):
            status[_run_name(case, method, seed)] = "audited"
        _save_status(status)
    print("[all requested pairs finished]")


if __name__ == "__main__":
    main()
