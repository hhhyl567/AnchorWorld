#!/usr/bin/env python3
"""【OT 特性】1×6 条带 sameflat：沿一轴看 OT 渐变，减少 2D 四向接缝干扰。"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "outputs/bary4_experiment/ot_showcase_1x6_strip"
PY = "/opt/conda/envs/smw/bin/python"
BASE = json.loads((ROOT / "configs/anchorworld_5x5_diagonal_desert_spring_flat_screen_ot.json").read_text())

_SKELETON_TAIL = (
    "wide horizontal ground sheet, aerial satellite terrain map, "
    "no dunes, no hills, no mounds, no domes, no rocks, no objects, no buildings, no vertical structures"
)

CASES = {
    "desert_valley": [
        ("desert_flat", [0, 0],
         "A perfectly flat and level sandy desert ground plane viewed straight down from above, "
         "smooth uniform rippled sand surface, flat as a table, warm orange and tan aerial terrain texture, "
         + _SKELETON_TAIL),
        ("valley_flat", [5, 0],
         "A perfectly flat and level green valley ground plane viewed straight down from above, "
         "flat grassy meadows with a winding blue river and scattered tiny low bushes, green aerial terrain texture, "
         + _SKELETON_TAIL),
    ],
    "snow_desert": [
        ("snow_flat", [0, 0],
         "A perfectly flat and level snow-covered ground plane viewed straight down from above, "
         "smooth uniform white snow surface hugging the ground like a table, cold white aerial terrain texture, "
         + _SKELETON_TAIL),
        ("desert_sand", [5, 0],
         "A perfectly flat and level sandy desert ground plane viewed straight down from above, "
         "smooth uniform rippled sand surface hugging the ground like a table, warm tan aerial terrain texture, "
         + _SKELETON_TAIL),
    ],
    "salt_meadow": [
        ("salt_flat", [0, 0],
         "A perfectly flat and level white dry salt flat ground plane viewed straight down from above, "
         "smooth pale salt crust hugging the ground like a table, sparse salt-crust texture only, "
         + _SKELETON_TAIL),
        ("spring_meadow", [5, 0],
         "A perfectly flat and level spring meadow ground plane viewed straight down from above, "
         "flat grassy green fields with a thin winding blue river, scattered tiny low bushes, "
         + _SKELETON_TAIL),
    ],
}


def _run_name(case: str, method: str, seed: int) -> str:
    return f"aw_otstrip_{case}_{method}_seed{seed}"


def _make_cfg(case: str, method: str, seed: int) -> dict:
    cfg = deepcopy(BASE)
    name = _run_name(case, method, seed)
    cfg["name"] = name
    cfg["grid"] = {"w": 6, "h": 1}
    cfg["anchors"] = [
        {"id": aid, "position": pos, "label": aid, "prompt": prompt}
        for aid, pos, prompt in CASES[case]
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
    m.pop("thin_ground", None)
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


def prepare(seeds: list[int]) -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    jobs = []
    for case in CASES:
        for seed in seeds:
            for method in ("bb", "ot"):
                cfg = _make_cfg(case, method, seed)
                name = cfg["name"]
                (ROOT / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
                jobs.append({"case": case, "method": method, "seed": seed, "run": name})
    man = {
        "experiment": "ot_showcase_1x6_strip",
        "tag": "【OT 特性】",
        "why": "5×5 二维缝干扰 OT 观感；1×6 条带突出条件渐变，找 OT 占优图。",
        "jobs": jobs,
        "code_sha256": {
            "scripts/run_ot_showcase_1x6_strip.py": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest()
        },
    }
    (EXP / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    st = {j["run"]: "pending" for j in jobs}
    if (EXP / "status.json").is_file():
        old = json.loads((EXP / "status.json").read_text())
        for k, v in old.items():
            if k in st and v in ("done", "rendered"):
                st[k] = v
    (EXP / "status.json").write_text(json.dumps(st, indent=2) + "\n")
    print(f"prepared {len(jobs)} → {EXP}")


def _save(st: dict) -> None:
    (EXP / "status.json").write_text(json.dumps(st, indent=2) + "\n")


def _render(out: Path) -> None:
    need = ["top", "oblique", "side"]
    if all((out / "previews" / f"gaussians_scene_{v}.png").is_file() for v in need):
        return
    cmd = [
        PY, str(ROOT / "scripts/render_tile_previews.py"),
        f"--ply={out / 'gaussians_scene.ply'}", f"--out={out / 'previews'}",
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
            print(f"[FAIL] {name}", flush=True)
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


def overview(seed: int) -> Path:
    from PIL import Image, ImageDraw, ImageFont
    try:
        fnt = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 14)
    except Exception:
        fnt = ImageFont.load_default()
    cases = list(CASES.keys())
    cell_w, cell_h = 480, 120
    head = 28
    W, H = cell_w * 2, head + len(cases) * (18 + cell_h)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), f"BB 1x6 seed{seed}", font=fnt, fill="black")
    draw.text((cell_w + 8, 6), f"OT 1x6 seed{seed}", font=fnt, fill="black")
    for r, case in enumerate(cases):
        y0 = head + r * (18 + cell_h)
        draw.text((6, y0), case, font=fnt, fill="#333")
        for c, method in enumerate(("bb", "ot")):
            p = ROOT / "outputs" / _run_name(case, method, seed) / "previews/gaussians_scene_top.png"
            if not p.is_file():
                continue
            im = Image.open(p).convert("RGB")
            im.thumbnail((cell_w - 8, cell_h - 4))
            canvas.paste(im, (c * cell_w + (cell_w - im.width) // 2, y0 + 16))
    out = EXP / f"overview_top_seed{seed}.jpg"
    canvas.save(out, quality=92)
    print("wrote", out)
    return out


def run(seeds: list[int]) -> None:
    prepare(seeds)
    st = json.loads((EXP / "status.json").read_text())
    for seed in seeds:
        for case in CASES:
            for method in ("bb", "ot"):
                _run_one(case, method, seed, st)
    print("[1x6 strip batch finished]")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,2025")
    ap.add_argument("--overview-only", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.overview_only:
        for s in seeds:
            overview(s)
    else:
        run(seeds)
        for s in seeds:
            overview(s)
