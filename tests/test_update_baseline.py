"""Tests for scripts.update_baseline CLI: scan outputs → write baseline JSON."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "update_baseline.py"


def _mk_outputs(tmp_path: Path, scenes: dict[str, dict]) -> Path:
    out = tmp_path / "outputs"
    out.mkdir()
    for name, report in scenes.items():
        d = out / name
        d.mkdir()
        (d / "eval_report.json").write_text(json.dumps(report))
    return out


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, cwd=str(ROOT),
    )


def _sample_report() -> dict:
    """A realistic-shape report; drift/pcr/seam values match the gates format."""
    return {
        "grid": [3, 3],
        "total_points": 4108224,
        "morph_summary": {
            "num_morph_tiles": 5,
            "centroid_drift_mean": 0.024,
            "centroid_drift_max": 0.041,
            "pointcount_ratio_min": 0.66,
            "pointcount_ratio_mean": 1.14,
        },
        "seam_signals": {
            "seam_delta_median": -4.50,
            "num_seam_points": 180420,
        },
        "gate_verdict": {"status": "pass"},
    }


def test_update_writes_baseline_file(tmp_path):
    outputs = _mk_outputs(tmp_path, {"scene_a": _sample_report()})
    out_path = tmp_path / "baseline.json"
    r = _run(["--outputs", str(outputs), "--out", str(out_path),
              "--build", "TestBuild"])
    assert r.returncode == 0, r.stderr
    data = json.loads(out_path.read_text())
    assert data["snapshot_build"] == "TestBuild"
    assert "scene_a" in data["scenes"]
    scene_a = data["scenes"]["scene_a"]
    # All expected dotted keys present
    assert scene_a["morph_summary.centroid_drift_mean"] == 0.024
    assert scene_a["morph_summary.pointcount_ratio_min"] == 0.66
    assert scene_a["seam_signals.seam_delta_median"] == -4.50
    assert scene_a["seam_signals.num_seam_points"] == 180420   # int-preserved
    assert scene_a["total_points"] == 4108224
    assert scene_a["grid"] == [3, 3]
    assert scene_a["gate_status"] == "pass"


def test_dry_run_does_not_write(tmp_path):
    outputs = _mk_outputs(tmp_path, {"scene_x": _sample_report()})
    out_path = tmp_path / "baseline.json"
    r = _run(["--outputs", str(outputs), "--out", str(out_path), "--dry-run"])
    assert r.returncode == 0, r.stderr
    assert "dry-run" in r.stdout
    assert not out_path.exists()


def test_scene_filter_preserves_untouched_scenes(tmp_path):
    """--scene X should update only scene X; other scenes in existing file stay."""
    # Seed an existing baseline with two scenes
    out_path = tmp_path / "baseline.json"
    out_path.write_text(json.dumps({
        "snapshot_build": "Old",
        "scenes": {
            "keep_me":  {"total_points": 111, "grid": [2, 2]},
            "update_me": {"total_points": 999, "grid": [1, 1]},
        },
    }))
    outputs = _mk_outputs(tmp_path, {"update_me": _sample_report()})
    r = _run(["--outputs", str(outputs), "--out", str(out_path),
              "--scene", "update_me", "--build", "New"])
    assert r.returncode == 0, r.stderr
    data = json.loads(out_path.read_text())
    assert "keep_me" in data["scenes"]
    assert data["scenes"]["keep_me"]["total_points"] == 111   # untouched
    assert data["scenes"]["update_me"]["total_points"] == 4108224  # fresh
    assert data["snapshot_build"] == "New"


def test_scene_missing_eval_report_skipped(tmp_path):
    # scene_bare has no eval_report.json → not in output
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (outputs / "scene_bare").mkdir()
    (outputs / "scene_full").mkdir()
    (outputs / "scene_full" / "eval_report.json").write_text(
        json.dumps(_sample_report()))
    out_path = tmp_path / "baseline.json"
    r = _run(["--outputs", str(outputs), "--out", str(out_path)])
    assert r.returncode == 0
    data = json.loads(out_path.read_text())
    assert set(data["scenes"].keys()) == {"scene_full"}


def test_partial_report_records_only_present_metrics(tmp_path):
    """A report missing some metrics should snapshot only what's actually there."""
    partial = {
        "grid": [1, 1],
        "total_points": 100,
        "morph_summary": {"num_morph_tiles": 0},
        # no seam_signals, no drift
    }
    outputs = _mk_outputs(tmp_path, {"tiny": partial})
    out_path = tmp_path / "baseline.json"
    r = _run(["--outputs", str(outputs), "--out", str(out_path)])
    assert r.returncode == 0
    data = json.loads(out_path.read_text())
    tiny = data["scenes"]["tiny"]
    assert tiny["morph_summary.num_morph_tiles"] == 0
    assert "morph_summary.centroid_drift_mean" not in tiny
    assert "seam_signals.seam_delta_median" not in tiny
