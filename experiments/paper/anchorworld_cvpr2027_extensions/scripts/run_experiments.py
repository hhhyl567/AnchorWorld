#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SOURCE = Path("/root/gpufree-data/StyleMorphWorld")
PY = "/opt/conda/envs/smw/bin/python"


def gpu_memory_mb() -> float:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        return float(out.strip().splitlines()[0])
    except Exception:
        return float("nan")


def run_command(cmd: list[str], log: Path) -> tuple[int, float, float]:
    peak = 0.0
    start = time.perf_counter()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        f.write("COMMAND: " + " ".join(cmd) + "\nSTART_UNIX: " + str(time.time()) + "\n")
        f.flush()
        proc = subprocess.Popen(cmd, cwd=SOURCE, stdout=f, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            peak = max(peak, gpu_memory_mb())
            time.sleep(1.0)
        peak = max(peak, gpu_memory_mb())
        elapsed = time.perf_counter() - start
        f.write(f"\nRETURN_CODE: {proc.returncode}\nELAPSED_S: {elapsed:.3f}\nPEAK_GPU_MEMORY_USED_MB_SAMPLED: {peak:.1f}\n")
    return proc.returncode, elapsed, peak


def render(run: Path) -> tuple[bool, float]:
    log = EXP / "logs/render" / f"{run.name}.log"
    cmd = [PY, str(SOURCE / "scripts/render_tile_previews.py"),
           f"--ply={run / 'gaussians_scene.ply'}", f"--out={run / 'previews'}",
           "--res=640", "--views=top,oblique,side", "--world_y_up=True"]
    rc, elapsed, _ = run_command(cmd, log)
    return rc == 0 and all((run / "previews" / f"gaussians_scene_{v}.png").is_file() for v in ("top", "oblique", "side")), elapsed


def cleanup_gaussians(run: Path) -> dict:
    paths = [run / "gaussians_scene.ply", run / "gaussians_scene.splat"]
    paths += list(run.glob("win_*/mesh.ply")) + list(run.glob("win_*/*.splat"))
    removed = []
    removed_bytes = 0
    for path in paths:
        if path.is_file():
            removed_bytes += path.stat().st_size
            removed.append(str(path.relative_to(run)))
            path.unlink()
    return {"removed_files": removed, "removed_bytes": removed_bytes}


def reusable_cache_files(source: Path) -> list[Path]:
    files = []
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(source)
        if rel.name == "world_coords_env.pt":
            files.append(path)
        elif rel.name.startswith("ss_class_") and rel.name.endswith("_coords.pt") and "_assembled_" not in rel.name:
            files.append(path)
        elif rel.parts[0] == "filament":
            files.append(path)
    return sorted(files)


def reuse_cache(run: Path, source_name: str) -> dict:
    source = Path(source_name)
    if not source.is_absolute():
        source = EXP / "outputs/topo" / source_name / "cache"
    if not source.is_dir():
        raise SystemExit(f"Missing cache source {source_name}: {source}")
    cache = run / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for src in reusable_cache_files(source):
        rel = src.relative_to(source)
        dst = cache / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise SystemExit(f"Refusing to overwrite cache file: {dst}")
        try:
            os.link(src, dst)
            method = "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            method = "copy"
        records.append({"path": str(rel), "method": method, "sha256": hashlib.sha256(src.read_bytes()).hexdigest()})
    report = {"source_run": source_name, "source_cache": str(source), "files": records,
              "excluded": ["world_coords.pt", "world_slat.pt", "world_zs.pt", "slat_init_noise.pt", "provenance_map.pt", "assembled geometry"]}
    (run / "cache_reuse.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def load_rows(group: str) -> list[dict]:
    with (EXP / f"experiments/{group}_manifest.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    unique = {}
    for row in rows:
        unique.setdefault(row["run"], row)
    return list(unique.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=("topo", "scale"), required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    status_path = EXP / f"experiments/{args.group}_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    completed = 0
    for row in load_rows(args.group):
        name = row["run"]
        if args.only and name != args.only:
            continue
        run = EXP / f"outputs/{args.group}" / name
        if status.get(name, {}).get("status") == "complete" and (run / "metrics/summary.json").is_file():
            continue
        if run.exists() and any(run.iterdir()):
            raise SystemExit(f"Refusing to mix an incomplete existing output: {run}")
        run.mkdir(parents=True, exist_ok=True)
        cfg_path = EXP / row["config"]
        cfg = json.loads(cfg_path.read_text())
        if cfg["experiment"].get("cache_source"):
            reuse_cache(run, cfg["experiment"]["cache_source"])
        log = EXP / f"logs/{args.group}" / f"{name}.log"
        status[name] = {"status": "running", "start_unix": time.time(), "config": str(cfg_path), "output": str(run)}
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        rc, elapsed, peak = run_command([PY, "-m", "pipeline.build_anchorworld", str(cfg_path), str(run), f"--seed={row['seed']}"], log)
        ply = run / "gaussians_scene.ply"
        if rc != 0 or not ply.is_file():
            status[name].update(status="failed", returncode=rc, elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            raise SystemExit(f"Generation failed: {name}; see {log}")
        rendered, render_s = render(run)
        if not rendered:
            status[name].update(status="render_failed", elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            raise SystemExit(f"Render failed; Gaussian files retained: {name}")
        ply_bytes = ply.stat().st_size
        ply_sha256 = hashlib.sha256(ply.read_bytes()).hexdigest()
        status[name].update(elapsed_s=elapsed, render_s=render_s, peak_gpu_memory_used_mb_sampled=peak,
                            ply_bytes=ply_bytes, ply_sha256=ply_sha256)
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        eval_log = EXP / f"logs/{args.group}" / f"{name}_eval.log"
        with eval_log.open("w") as f:
            proc = subprocess.run([PY, str(EXP / "scripts/evaluate_run.py"), str(run)], cwd=EXP,
                                  stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode != 0 or not (run / "metrics/summary.json").is_file():
            status[name].update(status="evaluation_failed")
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            raise SystemExit(f"Evaluation failed; Gaussian files retained: {name}; see {eval_log}")
        measured_failure = json.loads((run / "metrics/summary.json").read_text())["failure"]
        cleanup = {"removed_files": [], "removed_bytes": 0} if measured_failure else cleanup_gaussians(run)
        status[name].update(status="complete", returncode=rc, end_unix=time.time(),
                            measured_failure=measured_failure, gaussian_files_retained=measured_failure, cleanup=cleanup)
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        completed += 1
        print(f"[{args.group} complete {completed}] {name}: {elapsed:.1f}s, failure={measured_failure}, freed {cleanup['removed_bytes'] / 2**20:.1f} MiB", flush=True)
        if args.limit and completed >= args.limit:
            return


if __name__ == "__main__":
    main()
