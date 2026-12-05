#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
PY = "/opt/conda/envs/smw/bin/python"
METHODS = ("bb", "linear_b", "ob")


def load_rows() -> list[dict]:
    with (EXP / "experiments/main_manifest.tsv").open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def gpu_memory_mb() -> float:
    try:
        out = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
        ], text=True).strip().splitlines()[0]
        return float(out)
    except Exception:
        return float("nan")


def run_command(cmd: list[str], log: Path) -> tuple[int, float, float]:
    peak = 0.0
    start = time.perf_counter()
    with log.open("w") as f:
        f.write("COMMAND: " + " ".join(cmd) + "\n")
        f.write("START_UNIX: " + str(time.time()) + "\n")
        f.flush()
        proc = subprocess.Popen(cmd, cwd=SOURCE, stdout=f, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            peak = max(peak, gpu_memory_mb())
            time.sleep(1.0)
        peak = max(peak, gpu_memory_mb())
        f.write(f"\nRETURN_CODE: {proc.returncode}\nELAPSED_S: {time.perf_counter() - start:.3f}\nPEAK_GPU_MEMORY_USED_MB_SAMPLED: {peak:.1f}\n")
    return proc.returncode, time.perf_counter() - start, peak


def render(run_dir: Path) -> tuple[bool, float]:
    log = EXP / "logs/render" / f"{run_dir.name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(SOURCE / "scripts/render_tile_previews.py"),
           f"--ply={run_dir / 'gaussians_scene.ply'}", f"--out={run_dir / 'previews'}",
           "--res=640", "--views=top,oblique,side", "--world_y_up=True"]
    rc, elapsed, _ = run_command(cmd, log)
    return rc == 0 and all((run_dir / "previews" / f"gaussians_scene_{v}.png").is_file() for v in ("top", "oblique", "side")), elapsed


def cleanup_gaussians(run_dir: Path) -> dict:
    paths = [run_dir / "gaussians_scene.ply", run_dir / "gaussians_scene.splat"]
    paths += list(run_dir.glob("win_*/mesh.ply")) + list(run_dir.glob("win_*/*.splat"))
    removed_bytes = 0
    removed = []
    for path in paths:
        if path.is_file():
            removed_bytes += path.stat().st_size
            removed.append(str(path.relative_to(run_dir)))
            path.unlink()
    return {"removed_files": removed, "removed_bytes": removed_bytes}


def audit_pair(case: str, seed: int) -> dict:
    result = {"case_id": case, "seed": seed, "methods": {}}
    configs = {}
    for method in METHODS:
        name = f"aw_exp_{case}_{method}_seed{seed}"
        run = EXP / "outputs/main" / name
        cfg = json.loads((run / "config.json").read_text())
        configs[method] = cfg
        noise = json.loads((run / "debug/ss_noise.json").read_text())
        slat = json.loads((run / "debug/slat_noise.json").read_text())
        plan = json.loads((run / "debug/stage_plan.json").read_text())
        meta = json.loads((run / "gaussians_scene_meta.json").read_text())
        result["methods"][method] = {
            "run": name, "ss_noise_sha256": noise.get("sha256"),
            "slat_field_sha256": slat.get("field_sha256") or slat.get("sha256"),
            "stage_plan": plan, "num_gaussians": meta.get("num_gaussians"),
            "decode_mode": meta.get("mode"),
        }
    reference = configs["bb"]
    allowed = {"name", "morphing"}
    result["top_level_matched"] = all(
        {k: v for k, v in cfg.items() if k not in allowed} == {k: v for k, v in reference.items() if k not in allowed}
        for cfg in configs.values()
    )
    allowed_morph = {"seed", "cond_fusion", "ss_cond_fusion", "ot_spatial"}
    result["morphing_matched"] = all(
        {k: v for k, v in cfg["morphing"].items() if k not in allowed_morph} ==
        {k: v for k, v in reference["morphing"].items() if k not in allowed_morph}
        for cfg in configs.values()
    )
    result["same_ss_noise"] = len({m["ss_noise_sha256"] for m in result["methods"].values()}) == 1
    result["same_slat_noise_field"] = len({m["slat_field_sha256"] for m in result["methods"].values()}) == 1
    result["decoder_matched"] = len({m["decode_mode"] for m in result["methods"].values()}) == 1
    result["ok"] = all(result[k] for k in ("top_level_matched", "morphing_matched", "same_ss_noise", "same_slat_noise_field", "decoder_matched"))
    path = EXP / "experiments/audits" / f"{case}_seed{seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("main", "stage"), default="main")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    status_path = EXP / f"experiments/{args.group}_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    rows = load_rows()
    if args.group == "stage":
        rows = [r for r in rows if int(r["seed"]) == 2025]
    methods = METHODS if args.group == "main" else ("bo", "oo")
    completed = 0
    for row in rows:
        case, seed = row["case_id"], int(row["seed"])
        for method in methods:
            name = f"aw_exp_{case}_{method}_seed{seed}"
            if args.only and args.only != name:
                continue
            run = EXP / f"outputs/{args.group}" / name
            if status.get(name, {}).get("status") == "complete" and (run / "metrics/summary.json").is_file():
                continue
            if run.exists() and any(run.iterdir()):
                raise SystemExit(f"Refusing to mix an incomplete existing output: {run}")
            run.mkdir(parents=True, exist_ok=True)
            cfg = EXP / "configs" / f"{name}.json"
            log = EXP / f"logs/{args.group}/{name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            status[name] = {"status": "running", "start_unix": time.time(), "config": str(cfg), "output": str(run)}
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            cmd = [PY, "-m", "pipeline.build_anchorworld", str(cfg), str(run), f"--seed={seed}"]
            rc, elapsed, peak = run_command(cmd, log)
            ply = run / "gaussians_scene.ply"
            if rc != 0 or not ply.is_file():
                status[name].update(status="failed", returncode=rc, elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
                status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
                raise SystemExit(f"Generation failed: {name}; see {log}")
            rendered, render_s = render(run)
            if not rendered:
                status[name].update(status="render_failed", elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
                status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
                raise SystemExit(f"Render failed: {name}")
            ply_bytes = ply.stat().st_size
            ply_sha256 = hashlib.sha256(ply.read_bytes()).hexdigest()
            status[name].update(elapsed_s=elapsed, render_s=render_s, peak_gpu_memory_used_mb_sampled=peak)
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            eval_log = EXP / f"logs/{args.group}" / f"{name}_eval.log"
            with eval_log.open("w") as f:
                proc = subprocess.run(
                    [PY, str(EXP / "scripts/evaluate_runs.py"), f"--group={args.group}", f"--only={name}"],
                    cwd=EXP, stdout=f, stderr=subprocess.STDOUT,
                )
            if proc.returncode != 0 or not (run / "metrics/summary.json").is_file():
                status[name].update(status="evaluation_failed", elapsed_s=elapsed)
                status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
                raise SystemExit(f"Evaluation failed; Gaussian files retained: {name}")
            cleanup = cleanup_gaussians(run)
            status[name].update({
                "status": "complete", "returncode": rc, "elapsed_s": elapsed,
                "render_s": render_s, "peak_gpu_memory_used_mb_sampled": peak,
                "ply_bytes": ply_bytes, "ply_sha256": ply_sha256,
                "gaussian_files_retained": False, "cleanup": cleanup,
                "end_unix": time.time(),
            })
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            completed += 1
            print(f"[complete {completed}] {name}: {elapsed:.1f}s, rendered/evaluated, freed {cleanup['removed_bytes'] / 2**20:.1f} MiB", flush=True)
            if args.limit and completed >= args.limit:
                return
        if args.group == "main" and not args.only:
            required = [EXP / "outputs/main" / f"aw_exp_{case}_{m}_seed{seed}" / "metrics/summary.json" for m in METHODS]
            if all(p.is_file() for p in required):
                audit = audit_pair(case, seed)
                print(f"[audit] {case} seed={seed}: ok={audit['ok']}", flush=True)
                if not audit["ok"]:
                    raise SystemExit(f"Matched audit failed: {case} seed={seed}")


if __name__ == "__main__":
    main()
