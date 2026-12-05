#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

from run_generation import PY, SOURCE, run_command

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    with (EXP / "experiments/decoder_manifest.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    status_path = EXP / "experiments/decoder_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    for row in rows:
        condition = row["condition"]
        name = Path(row["config"]).stem
        src = EXP / "outputs/main" / row["source_ob"]
        out = EXP / "outputs/decoder" / name
        if status.get(name, {}).get("status") == "complete" and (out / f"metrics/decoder_{condition}.json").is_file():
            continue
        if not (src / "cache/world_slat.pt").is_file() or not (src / "cache/world_coords.pt").is_file():
            raise SystemExit(f"Decoder source must contain identical cached SLAT and coords: {src}")
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"Refusing to mix incomplete decoder output: {out}")
        out.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((EXP / row["config"]).read_text())
        morph = cfg["morphing"]
        cmd = [PY, str(SOURCE / "scripts/redecode_from_coords.py"),
               f"--src={src}", f"--out={out}", f"--config={EXP / row['config']}",
               "--reuse_slat", f"--decode_mode={morph['decode_mode']}",
               f"--logit_blend_emit={morph.get('logit_blend_emit', 'overlap')}",
               f"--overlap_opacity_mode={morph.get('overlap_opacity_mode', 'coverage')}"]
        log = EXP / "logs/decoder" / f"{name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        status[name] = {"status": "running", "source_ob": row["source_ob"], "start_unix": time.time()}
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        rc, elapsed, peak = run_command(cmd, log)
        if rc != 0 or not (out / "gaussians_scene.ply").is_file():
            status[name].update(status="failed", returncode=rc, elapsed_s=elapsed, peak_gpu_memory_used_mb_sampled=peak)
            status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
            raise SystemExit(f"Decoder failed: {name}; see {log}")
        splat = out / "gaussians_scene.splat"
        if splat.is_file():
            splat.unlink()
        meta = json.loads((out / "gaussians_scene_meta.json").read_text())
        coords_src = (src / "cache/world_coords.pt").read_bytes()
        coords_out = (out / "cache/world_coords.pt").read_bytes()
        if coords_src != coords_out:
            raise SystemExit(f"Occupancy mismatch after decoder run: {name}")
        status[name].update({
            "status": "complete", "returncode": rc, "elapsed_s": elapsed,
            "peak_gpu_memory_used_mb_sampled": peak, "num_gaussians": meta.get("num_gaussians"),
            "num_gaussians_raw": meta.get("num_gaussians_raw"),
            "num_gaussians_kept": meta.get("num_gaussians_kept"),
            "same_occupancy": True, "same_slat_source": str(src / "cache/world_slat.pt"),
            "ply_bytes": (out / "gaussians_scene.ply").stat().st_size,
        })
        status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
        print(f"[decoder complete] {name}: {elapsed:.1f}s", flush=True)
        eval_log = EXP / "logs/decoder" / f"{name}_eval.log"
        with eval_log.open("w") as f:
            subprocess.run([PY, str(EXP / "scripts/evaluate_decoder.py")], cwd=EXP, stdout=f, stderr=subprocess.STDOUT, check=True)
    subprocess.run([PY, str(EXP / "scripts/evaluate_decoder.py")], cwd=EXP, check=True)


if __name__ == "__main__":
    main()
