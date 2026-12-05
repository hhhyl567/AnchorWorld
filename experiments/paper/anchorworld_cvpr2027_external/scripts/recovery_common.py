from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SMW = Path("/root/gpufree-data/StyleMorphWorld")
PY = "/opt/conda/envs/smw/bin/python"
EXPECTED_TRANSFORM = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]


def corrected_summary(run: Path) -> dict | None:
    path = run / "metrics/summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text())
    if summary.get("coordinate_transform") == EXPECTED_TRANSFORM:
        return summary
    return None


def prepare_run(run: Path) -> str:
    summary_path = run / "metrics/summary.json"
    archive = EXP / "failed_runs/incorrect_vertical_transform" / run.name
    if summary_path.is_file():
        expected_hash = json.loads(summary_path.read_text())["native_ply_sha256"]
    else:
        expected_hash = json.loads((archive / "metrics/summary.json").read_text())["native_ply_sha256"]
    archive.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "previews", "scene_yup.json"):
        source = run / name
        if source.exists():
            target = archive / name
            if target.exists():
                raise FileExistsError(f"Recovery archive already contains {target}")
            shutil.move(str(source), str(target))
    for suffix in ("convert", "render", "eval"):
        source = EXP / "logs" / f"{run.name}_{suffix}.log"
        if source.is_file():
            shutil.move(str(source), str(archive / source.name))
    status_path = EXP / "experiments/status.json"
    status = json.loads(status_path.read_text())
    status[run.name]["status"] = "coordinate_recovery_running"
    status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
    return expected_hash


def finish_run(run: Path, scale: int, decode_s: float, native_sha_match: bool) -> dict:
    commands = [
        ([PY, str(EXP / "scripts/convert_zup_to_yup.py"), str(run / "scene_native.ply"),
          str(run / "scene_yup.ply"), "--scale", str(scale)], "convert"),
        ([PY, str(SMW / "scripts/render_tile_previews.py"), f"--ply={run / 'scene_yup.ply'}",
          f"--out={run / 'previews'}", "--res=640", "--views=top,oblique,side", "--world_y_up=True"], "render"),
        ([PY, str(EXP / "scripts/evaluate_run.py"), str(run)], "eval"),
    ]
    for command, suffix in commands:
        with (EXP / "logs" / f"{run.name}_{suffix}.log").open("w") as log:
            subprocess.run(command, cwd=EXP, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary_path = run / "metrics/summary.json"
    summary = json.loads(summary_path.read_text())
    archive = EXP / "failed_runs/incorrect_vertical_transform" / run.name
    original = json.loads((archive / "metrics/summary.json").read_text())
    count_match = summary["num_gaussians"] == original["num_gaussians"]
    if not count_match:
        raise RuntimeError(f"Recovered Gaussian count differs from the original generation: {run.name}")
    summary["coordinate_recovery"] = {
        "original_native_ply_sha256": original["native_ply_sha256"],
        "recovered_native_ply_sha256": summary["native_ply_sha256"],
        "native_sha_match": native_sha_match,
        "native_count_match": count_match,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    from run_experiments import cleanup
    removed = {"removed_files": [], "removed_bytes": 0} if summary["failure"] else cleanup(run)
    status_path = EXP / "experiments/status.json"
    status = json.loads(status_path.read_text())
    status[run.name].update(
        status="complete", measured_failure=summary["failure"], gaussian_files_retained=summary["failure"],
        cleanup=removed, coordinate_recovery_native_sha_match=native_sha_match,
        coordinate_recovery_native_count_match=count_match,
        coordinate_recovery_decode_s=decode_s, coordinate_recovery_end_unix=time.time(),
        coordinate_transform=EXPECTED_TRANSFORM,
    )
    status_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
    return summary
