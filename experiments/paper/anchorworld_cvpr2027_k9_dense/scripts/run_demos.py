#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from run_generation import PY, SOURCE, audit_pair, cleanup_gaussians, render, run_command

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest = json.loads((EXP / "experiments/demo_manifest.json").read_text())
    status_path = EXP / "experiments/main_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    for entry in manifest["runs"]:
        name = entry["name"]
        run = EXP / "outputs/main" / name
        if status.get(name, {}).get("status") == "complete" and (run / "metrics/summary.json").is_file():
            continue
        if run.exists() and any(run.iterdir()):
            raise SystemExit(f"Refusing to mix incomplete output: {run}")
        run.mkdir(parents=True, exist_ok=True)
        cfg = EXP / entry["config"]
        log = EXP / "logs/main" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        status[name] = {"status": "running", "start_unix": time.time(), "config": str(cfg), "output": str(run)}
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        rc, elapsed, peak = run_command([PY, "-m", "pipeline.build_anchorworld", str(cfg), str(run), "--seed=2025"], log)
        ply = run / "gaussians_scene.ply"
        if rc != 0 or not ply.is_file():
            status[name].update(status="failed", returncode=rc, elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            raise SystemExit(f"Generation failed: {name}; Gaussian files retained")
        rendered, render_s = render(run)
        if not rendered:
            status[name].update(status="render_failed", elapsed_s=elapsed)
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            raise SystemExit(f"Render failed: {name}; Gaussian files retained")
        status[name].update(elapsed_s=elapsed, render_s=render_s, peak_gpu_memory_used_mb_sampled=peak)
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        eval_log = EXP / "logs/main" / f"{name}_eval.log"
        with eval_log.open("w") as f:
            proc = subprocess.run([PY, str(EXP / "scripts/evaluate_runs.py"), "--group=main", f"--only={name}"], cwd=EXP, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0 or not (run / "metrics/summary.json").is_file():
            status[name].update(status="evaluation_failed", elapsed_s=elapsed)
            status_path.write_text(json.dumps(status, indent=2) + "\n")
            raise SystemExit(f"Evaluation failed: {name}; Gaussian files retained")
        ply_bytes = ply.stat().st_size
        ply_sha256 = hashlib.sha256(ply.read_bytes()).hexdigest()
        cleanup = cleanup_gaussians(run)
        status[name].update({
            "status": "complete", "returncode": rc, "elapsed_s": elapsed,
            "ply_bytes": ply_bytes, "ply_sha256": ply_sha256,
            "gaussian_files_retained": False, "cleanup": cleanup, "end_unix": time.time(),
        })
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        print(f"[complete] {name}: {elapsed:.1f}s; freed {cleanup['removed_bytes'] / 2**20:.1f} MiB", flush=True)
        if entry["group"] == "k9" and entry["method"] == "ob":
            audit = audit_pair("k9_mixed", 2025)
            if not audit["ok"]:
                raise SystemExit("K9 matched audit failed")
            subprocess.run([PY, str(EXP / "scripts/make_figures.py")], cwd=EXP, check=True)
            print("[complete] K9 comparison figure", flush=True)
    subprocess.run([PY, str(EXP / "scripts/make_figures.py")], cwd=EXP, check=True)
    (EXP / "experiments/DEMOS_COMPLETE").write_text("COMPLETE\n")


if __name__ == "__main__":
    main()
