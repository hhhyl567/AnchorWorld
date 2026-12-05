#!/usr/bin/env python3
"""Matched K9 reruns at two predeclared seeds. Does not touch seed 2025 outputs."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from run_generation import PY, SOURCE, audit_pair, cleanup_gaussians, render, run_command

EXP = Path(__file__).resolve().parents[1]
SEEDS = (1201, 2302, 3403)
METHODS = ("bb", "linear_b", "ob")


def write_config(method: str, seed: int) -> tuple[Path, str]:
    src = EXP / "configs" / f"aw_exp_k9_mixed_{method}_seed2025.json"
    cfg = json.loads(src.read_text())
    name = f"aw_exp_k9_mixed_{method}_seed{seed}"
    cfg["name"] = name
    cfg["morphing"]["seed"] = seed
    path = EXP / "configs" / f"{name}.json"
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    return path, name


def render_top_4096(run: Path) -> tuple[bool, float]:
    out = run / "previews_4096"
    log = EXP / "logs/render" / f"{run.name}_4096.log"
    cmd = [
        PY, str(SOURCE / "scripts/render_tile_previews.py"),
        f"--ply={run / 'gaussians_scene.ply'}", f"--out={out}",
        "--res=4096", "--views=top", "--world_y_up=True",
    ]
    rc, elapsed, _ = run_command(cmd, log)
    return rc == 0 and (out / "gaussians_scene_top.png").is_file(), elapsed


def main() -> None:
    status_path = EXP / "experiments/main_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    for seed in SEEDS:
        for method in METHODS:
            cfg_path, name = write_config(method, seed)
            run = EXP / "outputs/main" / name
            if status.get(name, {}).get("status") == "complete" and (run / "metrics/summary.json").is_file() and (run / "previews_4096/gaussians_scene_top.png").is_file():
                print(f"[skip] {name}", flush=True)
                continue
            if run.exists() and any(run.iterdir()) and status.get(name, {}).get("status") != "running":
                raise SystemExit(f"Refusing to mix incomplete output: {run}")
            run.mkdir(parents=True, exist_ok=True)
            log = EXP / "logs/main" / f"{name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            status[name] = {"status": "running", "start_unix": time.time(), "config": str(cfg_path), "output": str(run), "seed": seed}
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            rc, elapsed, peak = run_command(
                [PY, "-m", "pipeline.build_anchorworld", str(cfg_path), str(run), f"--seed={seed}"],
                log,
            )
            ply = run / "gaussians_scene.ply"
            if rc != 0 or not ply.is_file():
                status[name].update(status="failed", returncode=rc, elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
                status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
                raise SystemExit(f"Generation failed: {name}; Gaussian files retained")
            rendered, render_s = render(run)
            if not rendered:
                status[name].update(status="render_failed", elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
                status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
                raise SystemExit(f"Render failed: {name}; Gaussian files retained")
            hi_ok, hi_s = render_top_4096(run)
            if not hi_ok:
                status[name].update(status="render4096_failed", elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
                status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
                raise SystemExit(f"4096 render failed: {name}; Gaussian files retained")
            status[name].update(elapsed_s=elapsed, render_s=render_s, render4096_s=hi_s, peak_gpu_memory_used_mb_sampled=peak)
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            eval_log = EXP / "logs/main" / f"{name}_eval.log"
            import subprocess
            with eval_log.open("w") as handle:
                proc = subprocess.run(
                    [PY, str(EXP / "scripts/evaluate_runs.py"), "--group=main", f"--only={name}"],
                    cwd=EXP, stdout=handle, stderr=subprocess.STDOUT,
                )
            if proc.returncode != 0 or not (run / "metrics/summary.json").is_file():
                status[name].update(status="evaluation_failed", elapsed_s=elapsed)
                status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
                raise SystemExit(f"Evaluation failed: {name}; Gaussian files retained")
            ply_bytes = ply.stat().st_size
            ply_sha256 = hashlib.sha256(ply.read_bytes()).hexdigest()
            cleanup = cleanup_gaussians(run)
            status[name].update({
                "status": "complete", "returncode": rc, "elapsed_s": elapsed,
                "ply_bytes": ply_bytes, "ply_sha256": ply_sha256,
                "gaussian_files_retained": False, "cleanup": cleanup, "end_unix": time.time(),
            })
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            summary = json.loads((run / "metrics/summary.json").read_text())
            print(f"[complete] {name}: gen {elapsed:.1f}s AC {summary['AC']:.4f} RS {summary['RS']:.4f}", flush=True)
        audit = audit_pair("k9_mixed", seed)
        print(f"[audit] seed {seed} ok={audit['ok']}", flush=True)
        if not audit["ok"]:
            raise SystemExit(f"Matched audit failed for seed {seed}")
    print("EXTRA_SEEDS_DONE", flush=True)


if __name__ == "__main__":
    main()
