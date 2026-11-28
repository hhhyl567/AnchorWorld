#!/usr/bin/env python3
"""【OT 特性】两锚 sameflat showcase v2：严格共享平坦骨架，找 OT 占优例。

v1 混入城/工业高度锚 + thin_ground，边角易出球洞、OT 优势被淹没。
手册 §0.7 可用配方：2 个同骨架 flat 锚 + OT。本轮：
  - 仅 flat↔flat，prompt 共享「perfectly flat ground sheet」骨架，只换颜色/纹理
  - 对齐经典 desert_spring_flat_screen_ot：noise_screen，**不开 thin_ground**
  - OT vs BB(blend_center)，one_hot，logit coverage 解码
"""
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
EXP = ROOT / "outputs/bary4_experiment/ot_showcase_v2_sameflat"
PY = "/opt/conda/envs/smw/bin/python"
BASE = json.loads((ROOT / "configs/anchorworld_5x5_diagonal_desert_spring_flat_screen_ot.json").read_text())

# Shared flat skeleton prefix/suffix (fix2 language).
_SKELETON_HEAD = (
    "A perfectly flat and level {biome} ground plane viewed straight down from above, "
)
_SKELETON_TAIL = (
    "wide horizontal ground sheet, aerial satellite terrain map, "
    "no dunes, no hills, no mounds, no domes, no rocks, no objects, no buildings, no vertical structures"
)

CASES = {
    "desert_valley": {
        "anchors": [
            ("desert_flat", [0, 0],
             _SKELETON_HEAD.format(biome="sandy desert")
             + "smooth uniform rippled sand surface, flat as a table, warm orange and tan aerial terrain texture, "
             + _SKELETON_TAIL),
            ("valley_flat", [4, 4],
             _SKELETON_HEAD.format(biome="green valley")
             + "flat grassy meadows with a winding blue river and scattered tiny low bushes, green aerial terrain texture, "
             + _SKELETON_TAIL),
        ],
    },
    "desert_spring": {
        "anchors": [
            ("desert_sand", [0, 0],
             _SKELETON_HEAD.format(biome="sandy desert")
             + "smooth uniform rippled sand surface, flat as a table, warm orange and tan aerial terrain texture, "
             + _SKELETON_TAIL),
            ("spring_meadow", [4, 4],
             _SKELETON_HEAD.format(biome="spring meadow")
             + "flat grassy green fields with a thin winding blue river, scattered tiny low bushes, "
             + _SKELETON_TAIL),
        ],
    },
    "snow_desert": {
        "anchors": [
            ("snow_flat", [0, 0],
             _SKELETON_HEAD.format(biome="snow-covered")
             + "smooth uniform white snow surface hugging the ground like a table, cold white aerial terrain texture, "
             + _SKELETON_TAIL),
            ("desert_sand", [4, 4],
             _SKELETON_HEAD.format(biome="sandy desert")
             + "smooth uniform rippled sand surface hugging the ground like a table, warm tan aerial terrain texture, "
             + _SKELETON_TAIL),
        ],
    },
    "salt_meadow": {
        "anchors": [
            ("salt_flat", [0, 0],
             _SKELETON_HEAD.format(biome="white dry salt flat")
             + "smooth pale salt crust hugging the ground like a table, sparse salt-crust texture only, "
             + _SKELETON_TAIL),
            ("spring_meadow", [4, 4],
             _SKELETON_HEAD.format(biome="spring meadow")
             + "flat grassy green fields with a thin winding blue river, scattered tiny low bushes, "
             + _SKELETON_TAIL),
        ],
    },
    "snow_meadow": {
        "anchors": [
            ("snow_flat", [0, 0],
             _SKELETON_HEAD.format(biome="snow-covered")
             + "smooth uniform white snow surface hugging the ground like a table, cold white aerial terrain texture, "
             + _SKELETON_TAIL),
            ("spring_meadow", [4, 4],
             _SKELETON_HEAD.format(biome="spring meadow")
             + "flat grassy green fields with a thin winding blue river, scattered tiny low bushes, "
             + _SKELETON_TAIL),
        ],
    },
}

ORDER_SEEDS = [42]


def _run_name(case: str, method: str, seed: int) -> str:
    return f"aw_otflat_{case}_{method}_seed{seed}"


def _make_cfg(case: str, method: str, seed: int) -> dict:
    spec = CASES[case]
    cfg = deepcopy(BASE)
    name = _run_name(case, method, seed)
    cfg["name"] = name
    cfg["anchors"] = [
        {"id": aid, "position": pos, "label": aid, "prompt": prompt}
        for aid, pos, prompt in spec["anchors"]
    ]
    m = cfg["morphing"]
    m["seed"] = seed
    m["one_hot_at_anchors"] = True
    m["drop_underside"] = True
    m["ground_align"] = {"percentile": 15, "smooth": 1}
    m["noise_screen"] = {
        "max_tries": 8,
        "max_thick_frac": 0.15,
        "screen_steps": 12,
        "thick_thresh": 24.0,
    }
    # Classic flat_screen OT: no thin_ground (avoids punching rounded voids).
    m.pop("thin_ground", None)
    m.pop("blend_schedule", None)
    m.pop("ss_cond_fusion", None)
    m.pop("slat_cond_fusion", None)
    m.pop("slat_coord_noise", None)
    m.pop("audit_stage_noise", None)
    m.pop("condition_norm_restore", None)
    m.pop("ot_spatial", None)
    if method == "ot":
        m["cond_fusion"] = "ot"
        m["ot_method"] = "hungarian"
        m["ot_max_iter"] = 20
    else:
        m["cond_fusion"] = "blend_center"
        m.pop("ot_method", None)
        m.pop("ot_max_iter", None)
    return cfg


def prepare(seeds: list[int] | None = None) -> None:
    seeds = seeds or ORDER_SEEDS
    EXP.mkdir(parents=True, exist_ok=True)
    jobs = []
    prompts = {}
    for case, spec in CASES.items():
        prompts[case] = [
            {"id": a, "position": p, "prompt": t}
            for a, p, t in spec["anchors"]
        ]
        for seed in seeds:
            for method in ("bb", "ot"):
                cfg = _make_cfg(case, method, seed)
                name = cfg["name"]
                (ROOT / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
                jobs.append({
                    "case": case, "method": method, "seed": seed,
                    "run": name, "config": f"configs/{name}.json", "status": "pending",
                })
    code = [
        "core/ot_cond_fusion.py",
        "core/anchorworld/world_multidiffusion.py",
        "pipeline/build_anchorworld.py",
    ]
    man = {
        "experiment": "ot_showcase_v2_sameflat",
        "tag": "【OT 特性】",
        "why": "v1 城/工业+thin_ground 边角球洞；改严格 sameflat 骨架 + 经典 flat_screen（无 thin_ground）找 OT 占优。",
        "methods": {
            "ot": "cond_fusion=ot, one_hot, noise_screen, no thin_ground, drop_underside, ground_align",
            "bb": "cond_fusion=blend_center, same decode/post",
        },
        "code_sha256": {r: hashlib.sha256((ROOT / r).read_bytes()).hexdigest() for r in code},
        "jobs": jobs,
    }
    (EXP / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    (EXP / "prompts.json").write_text(json.dumps(prompts, indent=2, ensure_ascii=False) + "\n")
    st = {j["run"]: "pending" for j in jobs}
    old = {}
    if (EXP / "status.json").is_file():
        old = json.loads((EXP / "status.json").read_text())
    for k, v in old.items():
        if k in st and v in ("done", "rendered", "audited"):
            st[k] = v
    (EXP / "status.json").write_text(json.dumps(st, indent=2) + "\n")
    print(f"prepared {len(jobs)} jobs → {EXP}")


def _status() -> dict:
    return json.loads((EXP / "status.json").read_text())


def _save(st: dict) -> None:
    (EXP / "status.json").write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n")


def _render(out: Path) -> None:
    ply = out / "gaussians_scene.ply"
    need = ["top", "oblique", "side"]
    if all((out / "previews" / f"gaussians_scene_{v}.png").is_file() for v in need):
        return
    cmd = [
        PY, str(ROOT / "scripts/render_tile_previews.py"),
        f"--ply={ply}", f"--out={out / 'previews'}",
        "--res=640", "--views=top,oblique,side", "--world_y_up=True",
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def _run_one(case: str, method: str, seed: int, st: dict) -> None:
    name = _run_name(case, method, seed)
    out = ROOT / "outputs" / name
    cfg = ROOT / "configs" / f"{name}.json"
    log_dir = EXP / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{name}.log"
    if out.is_dir() and (out / "gaussians_scene.ply").is_file():
        print(f"[skip] {name}", flush=True)
    else:
        if out.exists():
            shutil.rmtree(out)
        cmd = [PY, "-m", "pipeline.build_anchorworld", str(cfg), str(out), f"--seed={seed}"]
        print(f"[run] {name}", flush=True)
        st[name] = "running"
        _save(st)
        t0 = time.perf_counter()
        with log.open("w") as f:
            proc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
        st[f"{name}__s"] = round(time.perf_counter() - t0, 1)
        if proc.returncode != 0 or not (out / "gaussians_scene.ply").is_file():
            st[name] = "failed"
            _save(st)
            print(f"[FAIL] {name} rc={proc.returncode}", flush=True)
            return
        st[name] = "done"
        _save(st)
    try:
        _render(out)
        st[name] = "rendered"
    except Exception as e:
        st[name] = "render_failed"
        print(f"[FAIL render] {name}: {e}", flush=True)
    _save(st)


def _pair_audit(case: str, seed: int) -> dict:
    bb = ROOT / "outputs" / _run_name(case, "bb", seed)
    ot = ROOT / "outputs" / _run_name(case, "ot", seed)
    audit = {"case": case, "seed": seed}
    for method, run in (("bb", bb), ("ot", ot)):
        log = EXP / "logs" / f"{run.name}.log"
        text = log.read_text(errors="replace") if log.is_file() else ""
        fusion = re.search(r"cond_fusion=(\S+)", text)
        ss_noise = re.search(r"\[ss\] noise sha256=([0-9a-f]+)", text)
        sn = run / "debug/ss_noise.json"
        sha = ss_noise.group(1) if ss_noise else None
        if sn.is_file():
            sha = sha or json.loads(sn.read_text()).get("sha256")
        audit[method] = {
            "fusion": fusion.group(1) if fusion else None,
            "ss_noise_sha": sha,
            "has_top": (run / "previews/gaussians_scene_top.png").is_file(),
        }
    audit["same_ss_init"] = bool(
        audit["bb"]["ss_noise_sha"] and audit["bb"]["ss_noise_sha"] == audit["ot"]["ss_noise_sha"]
    )
    path = EXP / "audits" / f"{case}_seed{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def run(seeds: list[int] | None = None) -> None:
    seeds = seeds or ORDER_SEEDS
    prepare(seeds)
    st = _status()
    for seed in seeds:
        for case in CASES:
            for method in ("bb", "ot"):
                _run_one(case, method, seed, st)
            a = _pair_audit(case, seed)
            print(f"[audit] {case} seed{seed} same_ss={a.get('same_ss_init')}", flush=True)
    print("[showcase v2 seed batch finished]")


def overview(seed: int = 42) -> Path:
    from PIL import Image, ImageDraw, ImageFont
    font_path = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    try:
        fnt = ImageFont.truetype(font_path, 15)
        fnt_s = ImageFont.truetype(font_path, 12)
    except Exception:
        fnt = fnt_s = ImageFont.load_default()
    cases = list(CASES.keys())
    cols = [("bb", "BB blend_center"), ("ot", "OT")]
    cell = 320
    head, rowlab = 36, 22
    W, H = cell * 2, head + len(cases) * (rowlab + cell)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    for c, (_m, t) in enumerate(cols):
        draw.text((c * cell + 8, 8), f"{t} seed{seed}", font=fnt, fill="black")
    for r, case in enumerate(cases):
        y0 = head + r * (rowlab + cell)
        draw.text((6, y0), case, font=fnt_s, fill="#333")
        for c, (method, _t) in enumerate(cols):
            p = ROOT / "outputs" / _run_name(case, method, seed) / "previews/gaussians_scene_top.png"
            im = Image.open(p).convert("RGB")
            im.thumbnail((cell - 8, cell - 8))
            canvas.paste(im, (c * cell + (cell - im.width) // 2, y0 + rowlab))
    out = EXP / f"overview_top_seed{seed}.jpg"
    canvas.save(out, quality=92)
    print("wrote", out)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--cases", default="", help="comma subset of CASES keys")
    ap.add_argument("--overview-only", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.cases.strip():
        keep = {c.strip() for c in args.cases.split(",") if c.strip()}
        for k in list(CASES.keys()):
            if k not in keep:
                del CASES[k]
        if not CASES:
            raise SystemExit("no cases left after --cases filter")
    if args.prepare_only:
        prepare(seeds)
    elif args.overview_only:
        for s in seeds:
            overview(s)
    else:
        run(seeds)
        for s in seeds:
            overview(s)
