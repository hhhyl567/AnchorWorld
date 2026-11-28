#!/usr/bin/env python3
"""Run the same config over several seeds; keep the lowest white-hole run.

White holes are seed-dominated (3-seed max/min often >10×). Training-free
pin / mid / SLAT-reseed barely move a bad SS draw. The practical lever is
to sample a few seeds and keep the cleanest.

Optional two-phase screen (validated ρ≈0.93 on 8 thin seeds):
  --screen_slat_steps 8 --screen_top_k 2
runs every seed with short SLAT, then finishes only the top-k with full steps.

Usage:
  python scripts/run_seed_tournament.py \\
    --config configs/anchorworld_5x5_four_corners_daycity_mid_blend.json \\
    --out_prefix outputs/aw_tour_mid \\
    --seeds 42,7,2025,100,999 \\
    --screen_slat_steps 8 --screen_top_k 2
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _run_build(py: str, config: Path, seed: int, out: Path, log: Path) -> None:
    cmd = [
        py, "-m", "pipeline.build_anchorworld",
        "--config", str(config),
        "--seed", str(seed),
        "--out", str(out),
    ]
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=str(_ROOT), stdout=f, stderr=subprocess.STDOUT, check=True)
    prev = [
        py, "scripts/render_tile_previews.py",
        "--ply", str(out / "gaussians_scene.ply"),
        "--out", str(out / "previews"),
        "--res", "800", "--world_y_up", "--views", "top,side",
    ]
    subprocess.run(prev, cwd=str(_ROOT), check=True)


def _patch_seed(out: Path, seed: int) -> None:
    cfg_path = out / "config.json"
    if not cfg_path.exists():
        return
    try:
        cfg = json.loads(cfg_path.read_text())
        cfg.setdefault("morphing", {})["seed"] = int(seed)
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    except Exception as e:
        print(f"[tour] warn: could not patch seed in config: {e}")


def run_tournament(
    *,
    config: str,
    out_prefix: str,
    seeds: list[int] | str,
    python: str = "/opt/conda/envs/smw/bin/python",
    keep_name: str = "",
    skip_existing: bool = False,
    screen_slat_steps: int = 0,
    screen_top_k: int = 2,
) -> str:
    from scripts.eval_world import eval_run

    if isinstance(seeds, str):
        seed_list = [int(x) for x in str(seeds).split(",") if x.strip()]
    else:
        seed_list = [int(x) for x in seeds]
    py = python
    cfg_path = Path(config)
    if not cfg_path.is_absolute():
        cfg_path = _ROOT / cfg_path
    base_cfg = json.loads(cfg_path.read_text())
    # Children are one-shot (--seed). Drop the tournament block so a missed flag cannot recurse.
    base_cfg.get("morphing", {}).pop("seed_tournament", None)
    full_slat = int((base_cfg.get("morphing") or {}).get("slat_steps", 25))

    screen_cfg_path = None
    if screen_slat_steps and int(screen_slat_steps) > 0:
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, dir=str(_ROOT / "outputs")
        )
        screen_cfg = json.loads(json.dumps(base_cfg))
        screen_cfg.setdefault("morphing", {})["slat_steps"] = int(screen_slat_steps)
        screen_cfg["name"] = (screen_cfg.get("name") or "tour") + f"_s{int(screen_slat_steps)}"
        json.dump(screen_cfg, tmp, indent=2)
        tmp.write("\n")
        tmp.close()
        screen_cfg_path = Path(tmp.name)
        print(
            f"[tour] screen pass slat_steps={int(screen_slat_steps)} "
            f"→ finish top {int(screen_top_k)} with slat_steps={full_slat}"
        )

    rows = []
    for seed in seed_list:
        out = Path(f"{out_prefix}_seed{seed}")
        if not out.is_absolute():
            out = _ROOT / out
        log = out.parent / f"_tour_{out.name}.log"
        top = out / "previews" / "gaussians_scene_top.png"
        use_cfg = screen_cfg_path if screen_cfg_path is not None else cfg_path
        if screen_cfg_path is None:
            # Write a one-shot config without seed_tournament next to the screen file pattern.
            solo = json.loads(json.dumps(base_cfg))
            tmp = tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, dir=str(_ROOT / "outputs")
            )
            json.dump(solo, tmp, indent=2)
            tmp.write("\n")
            tmp.close()
            use_cfg = Path(tmp.name)
        if skip_existing and top.exists() and (out / "gaussians_scene.ply").exists():
            print(f"[tour] seed={seed} skip existing → {out}")
        else:
            print(f"[tour] seed={seed} → {out} (cfg={use_cfg.name})")
            _run_build(py, use_cfg, seed, out, log)
        _patch_seed(out, seed)
        r = eval_run(out)
        white = int((r.get("holes") or {}).get("white_interior") or 10**9)
        rows.append({
            "white": white,
            "seed": seed,
            "out": out,
            "r": r,
            "phase": "screen" if screen_cfg_path else "full",
        })
        print(f"[tour] seed={seed} white={white}")

    rows.sort(key=lambda t: t["white"])
    if screen_cfg_path is not None:
        top_k = max(1, min(int(screen_top_k), len(rows)))
        print(f"[tour] finishing top {top_k}: {[t['seed'] for t in rows[:top_k]]}")
        for item in rows[:top_k]:
            seed = item["seed"]
            src = item["out"]
            out = Path(f"{out_prefix}_full_seed{seed}")
            if not out.is_absolute():
                out = _ROOT / out
            log = out.parent / f"_tour_{out.name}.log"
            print(f"[tour] full finish seed={seed} → {out}")
            cmd = [
                py, "scripts/reslat_with_neg.py",
                "--src", str(src),
                "--out", str(out),
                "--seed", str(seed),
                "--slat_steps", str(full_slat),
            ]
            with open(log, "w") as f:
                subprocess.run(cmd, cwd=str(_ROOT), stdout=f, stderr=subprocess.STDOUT, check=True)
            r = eval_run(out)
            white = int((r.get("holes") or {}).get("white_interior") or 10**9)
            item.update({"white": white, "out": out, "r": r, "phase": "full"})
            print(f"[tour] seed={seed} full white={white}")
        rows.sort(key=lambda t: (0 if t["phase"] == "full" else 1, t["white"]))
        finished = [t for t in rows if t["phase"] == "full"]
        best = min(finished, key=lambda t: t["white"]) if finished else rows[0]
        screen_cfg_path.unlink(missing_ok=True)
    else:
        best = rows[0]

    print("[tour] ranking:")
    for t in sorted(rows, key=lambda x: x["white"]):
        mark = " ← KEEP" if t["seed"] == best["seed"] and t["out"] == best["out"] else ""
        print(f"  seed={t['seed']} white={t['white']} phase={t['phase']}  {t['out'].name}{mark}")

    summary = {
        "best_seed": best["seed"],
        "best_white": best["white"],
        "best_out": str(best["out"]),
        "screen_slat_steps": int(screen_slat_steps) or None,
        "screen_top_k": int(screen_top_k) if screen_slat_steps else None,
        "all": [
            {
                "seed": t["seed"],
                "white": t["white"],
                "phase": t["phase"],
                "out": str(t["out"]),
            }
            for t in sorted(rows, key=lambda x: x["white"])
        ],
    }
    sum_path = Path(str(out_prefix) + "_tournament.json")
    if not sum_path.is_absolute():
        sum_path = _ROOT / sum_path
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[tour] wrote {sum_path}")

    if keep_name:
        keep = Path(keep_name)
        if not keep.is_absolute():
            keep = _ROOT / keep
        if keep.exists():
            shutil.rmtree(keep)
        shutil.copytree(best["out"], keep)
        print(f"[tour] copied best → {keep}")
        return str(keep / "gaussians_scene.ply")
    return str(best["out"] / "gaussians_scene.ply")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--seeds", default="42,7,2025")
    ap.add_argument("--python", default="/opt/conda/envs/smw/bin/python")
    ap.add_argument("--keep_name", default="", help="copy best run to this dir")
    ap.add_argument(
        "--skip_existing",
        action="store_true",
        help="reuse runs that already have previews/gaussians_scene_top.png",
    )
    ap.add_argument(
        "--screen_slat_steps",
        type=int,
        default=0,
        help="if >0, first pass every seed with this many SLAT steps",
    )
    ap.add_argument(
        "--screen_top_k",
        type=int,
        default=2,
        help="after screen, finish this many best seeds with full SLAT",
    )
    args = ap.parse_args()
    run_tournament(
        config=args.config,
        out_prefix=args.out_prefix,
        seeds=args.seeds,
        python=args.python,
        keep_name=args.keep_name,
        skip_existing=args.skip_existing,
        screen_slat_steps=args.screen_slat_steps,
        screen_top_k=args.screen_top_k,
    )


if __name__ == "__main__":
    main()
