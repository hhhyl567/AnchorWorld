#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SMW = Path("/root/gpufree-data/StyleMorphWorld")
TW = Path("/root/gpufree-data/3DGS/TRELLISWORLD")
PY = "/opt/conda/envs/smw/bin/python"
TW_PY = str(TW / ".venv/bin/python")


def gpu_memory_mb() -> float:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        return float(out.strip().splitlines()[0])
    except Exception:
        return float("nan")


def run_command(cmd: list[str], log: Path, cwd: Path, env=None) -> tuple[int, float, float]:
    start = time.perf_counter()
    peak = 0.0
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        f.write("COMMAND: " + " ".join(cmd) + "\nSTART_UNIX: " + str(time.time()) + "\n")
        f.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            peak = max(peak, gpu_memory_mb())
            time.sleep(1.0)
        peak = max(peak, gpu_memory_mb())
        elapsed = time.perf_counter() - start
        f.write(f"\nRETURN_CODE: {proc.returncode}\nELAPSED_S: {elapsed:.3f}\nPEAK_GPU_MEMORY_USED_MB_SAMPLED: {peak:.1f}\n")
    return proc.returncode, elapsed, peak


def cleanup(run: Path) -> dict:
    paths = [run / "scene_native.ply", run / "scene_yup.ply", run / "scene.ply", run / "gaussians.pt"]
    paths += list(run.glob("tiles/*.ply")) + list(run.glob("logs/*/*.ply")) + list(run.glob("logs/*/*.spz"))
    removed = []
    size = 0
    for path in paths:
        if path.is_file():
            size += path.stat().st_size
            removed.append(str(path.relative_to(run)))
            path.unlink()
    return {"removed_files": removed, "removed_bytes": size}


def load_rows() -> list[dict]:
    with (EXP / "experiments/manifest.tsv").open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("map2world_stage1", "trellisworld_reproduction"))
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    status_path = EXP / "experiments/status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    completed = 0
    for row in load_rows():
        name = row["run"]
        if args.method and row["method"] != args.method:
            continue
        if args.only and name != args.only:
            continue
        run = EXP / "outputs" / name
        if status.get(name, {}).get("status") == "complete" and (run / "metrics/summary.json").is_file():
            continue
        if run.exists():
            raise SystemExit(f"Refusing to mix an incomplete existing output: {run}")
        cfg = json.loads((EXP / row["config"]).read_text())
        status[name] = {"status": "running", "start_unix": time.time(), "output": str(run)}
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        log = EXP / "logs" / f"{name}.log"
        if row["method"] == "trellisworld_reproduction":
            cmd = [TW_PY, "-m", "trellisworld.cli", "generate", "--config",
                   str(EXP / "trellisworld_configs" / f"{name}.json"), "--output", str(run)]
            cudnn_lib = next((TW / ".venv/lib").glob("python*/site-packages/nvidia/cudnn/lib"))
            library_path = str(cudnn_lib)
            if os.environ.get("LD_LIBRARY_PATH"):
                library_path += os.pathsep + os.environ["LD_LIBRARY_PATH"]
            env = dict(os.environ, LD_LIBRARY_PATH=library_path)
            rc, elapsed, peak = run_command(cmd, log, TW, env=env)
            native = run / "scene.ply"
        else:
            run.mkdir(parents=True)
            presets = run / "scale_presets"
            if not presets.exists():
                presets.symlink_to(TW.parent / "Map2World/upstream/Map2World/scale_presets", target_is_directory=True)
            cmd = [PY, str(EXP / "scripts/run_map2world_stage1.py"), "--size", "3", "3", "1",
                   "--scale_level", "2", "--segmap", cfg["conversion"]["segment_map"],
                   "--seed", str(row["seed"]), "--no_preset_noise", "--prompt", *[a["prompt"] for a in cfg["anchors"]]]
            env = dict(os.environ, HF_HUB_OFFLINE="1", ATTN_BACKEND="xformers")
            rc, elapsed, peak = run_command(cmd, log, run, env=env)
            retained = sorted(run.glob("logs/*/stage1_sample.retained.ply"))
            native = run / "scene_native.ply"
            if len(retained) == 1 and not native.exists():
                os.link(retained[0], native)
        if rc != 0 or not native.is_file():
            status[name].update(status="failed", returncode=rc, elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            raise SystemExit(f"Generation failed: {name}; see {log}")
        status[name].update(elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        conversion_scale = "3" if row["method"] == "map2world_stage1" else "1"
        rc, _, _ = run_command([PY, str(EXP / "scripts/convert_zup_to_yup.py"), str(native), str(run / "scene_yup.ply"),
                                "--scale", conversion_scale], EXP / "logs" / f"{name}_convert.log", EXP)
        if rc != 0:
            raise SystemExit(f"Coordinate conversion failed; native PLY retained: {name}")
        cmd = [PY, str(SMW / "scripts/render_tile_previews.py"), f"--ply={run / 'scene_yup.ply'}",
               f"--out={run / 'previews'}", "--res=640", "--views=top,oblique,side", "--world_y_up=True"]
        rc, render_s, _ = run_command(cmd, EXP / "logs" / f"{name}_render.log", EXP)
        if rc != 0 or not all((run / "previews" / f"scene_yup_{v}.png").is_file() for v in ("top", "oblique", "side")):
            raise SystemExit(f"Rendering failed; Gaussian files retained: {name}")
        status[name]["render_s"] = render_s
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        with (EXP / "logs" / f"{name}_eval.log").open("w") as f:
            proc = subprocess.run([PY, str(EXP / "scripts/evaluate_run.py"), str(run)], cwd=EXP, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0 or not (run / "metrics/summary.json").is_file():
            status[name]["status"] = "evaluation_failed"
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            raise SystemExit(f"Evaluation failed; Gaussian files retained: {name}")
        failure = json.loads((run / "metrics/summary.json").read_text())["failure"]
        removed = {"removed_files": [], "removed_bytes": 0} if failure else cleanup(run)
        status[name].update(status="complete", returncode=0, end_unix=time.time(), measured_failure=failure,
                            gaussian_files_retained=failure, cleanup=removed)
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        completed += 1
        print(f"[external complete {completed}] {name}: {elapsed:.1f}s, failure={failure}, freed {removed['removed_bytes']/2**20:.1f} MiB", flush=True)
        if args.limit and completed >= args.limit:
            return


if __name__ == "__main__":
    main()
