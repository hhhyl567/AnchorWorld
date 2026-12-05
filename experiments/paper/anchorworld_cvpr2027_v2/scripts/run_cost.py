#!/usr/bin/env python3
from __future__ import annotations

import json
import time
from pathlib import Path

from run_generation import PY, cleanup_gaussians, render, run_command

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    source_run = "aw_exp_v2_case01_city_oldtown_ob_seed2025"
    cfg = EXP / "configs" / f"{source_run}.json"
    cold = EXP / "outputs/main" / source_run
    if not (cold / "metrics/summary.json").is_file():
        raise SystemExit(f"Missing evaluated cold run: {cold}")
    status_path = EXP / "experiments/cost_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    main_status = json.loads((EXP / "experiments/main_status.json").read_text())
    status["cold"] = {"run": source_run, **main_status[source_run]}
    status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
    for index in range(1, 6):
        name = f"ob_cost_warm_{index}"
        out = EXP / "outputs/cost" / name
        if status.get(name, {}).get("status") == "complete":
            continue
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"Refusing to mix incomplete cost output: {out}")
        out.mkdir(parents=True, exist_ok=True)
        log = EXP / "logs/cost" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        status[name] = {"status": "running", "start_unix": time.time()}
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        rc, elapsed, peak = run_command([PY, "-m", "pipeline.build_anchorworld", str(cfg), str(out), "--seed=2025"], log)
        if rc != 0 or not (out / "gaussians_scene.ply").is_file():
            status[name].update(status="failed", returncode=rc, elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            raise SystemExit(f"Warm cost run failed: {name}")
        rendered, render_s = render(out)
        if not rendered:
            raise SystemExit(f"Warm cost render failed; Gaussian files retained: {name}")
        ply_bytes = (out / "gaussians_scene.ply").stat().st_size
        meta = json.loads((out / "gaussians_scene_meta.json").read_text())
        cleanup = cleanup_gaussians(out)
        status[name].update(status="complete", elapsed_s=elapsed, render_s=render_s,
                            peak_gpu_memory_used_mb_sampled=peak, num_gaussians=meta.get("num_gaussians"),
                            ply_bytes=ply_bytes, gaussian_files_retained=False, cleanup=cleanup)
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        print(f"[cost warm {index}/5] {elapsed:.1f}s, peak {peak:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
