"""Tests for scripts.check_quality_gates CLI: exit codes + JSON output."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_quality_gates.py"


def _mk_outputs(tmp_path: Path, scenes: dict[str, dict]) -> Path:
    """Materialize a fake outputs/ tree with one eval_report.json per scene."""
    out = tmp_path / "outputs"
    out.mkdir()
    for name, report in scenes.items():
        d = out / name
        d.mkdir()
        (d / "eval_report.json").write_text(json.dumps(report))
    return out


def _mk_gate_cfg(tmp_path: Path) -> Path:
    cfg = {
        "default": {
            "morph_summary.centroid_drift_mean": {"warn_above": 0.05, "fail_above": 0.08},
        },
        "per_scene": {},
    }
    p = tmp_path / "gates.json"
    p.write_text(json.dumps(cfg))
    return p


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, cwd=str(ROOT),
    )


def test_check_gate_all_pass_exits_zero(tmp_path):
    outputs = _mk_outputs(tmp_path, {
        "sceneA": {"morph_summary": {"centroid_drift_mean": 0.02}},
        "sceneB": {"morph_summary": {"centroid_drift_mean": 0.04}},
    })
    cfg = _mk_gate_cfg(tmp_path)
    r = _run(["--outputs", str(outputs), "--gate-config", str(cfg), "--json"])
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    statuses = {s["scene"]: s["status"] for s in data["scenes"]}
    assert statuses == {"sceneA": "pass", "sceneB": "pass"}


def test_check_gate_any_fail_exits_one(tmp_path):
    outputs = _mk_outputs(tmp_path, {
        "sceneA": {"morph_summary": {"centroid_drift_mean": 0.02}},
        "sceneBad": {"morph_summary": {"centroid_drift_mean": 0.20}},   # > fail
    })
    cfg = _mk_gate_cfg(tmp_path)
    r = _run(["--outputs", str(outputs), "--gate-config", str(cfg)])
    assert r.returncode == 1, f"stdout={r.stdout} stderr={r.stderr}"
    assert "sceneBad" in r.stdout
    assert "fail" in r.stdout.lower()


def test_check_gate_strict_treats_warn_as_fail(tmp_path):
    outputs = _mk_outputs(tmp_path, {
        "sceneWarn": {"morph_summary": {"centroid_drift_mean": 0.06}},  # warn
    })
    cfg = _mk_gate_cfg(tmp_path)
    r = _run(["--outputs", str(outputs), "--gate-config", str(cfg)])
    assert r.returncode == 0
    r2 = _run(["--outputs", str(outputs), "--gate-config", str(cfg), "--strict"])
    assert r2.returncode == 1


def test_check_gate_scene_filter(tmp_path):
    outputs = _mk_outputs(tmp_path, {
        "sceneA": {"morph_summary": {"centroid_drift_mean": 0.02}},
        "sceneBad": {"morph_summary": {"centroid_drift_mean": 0.20}},
    })
    cfg = _mk_gate_cfg(tmp_path)
    r = _run(["--outputs", str(outputs), "--gate-config", str(cfg),
              "--scene", "sceneA", "--json"])
    assert r.returncode == 0
    data = json.loads(r.stdout)
    assert [s["scene"] for s in data["scenes"]] == ["sceneA"]


def test_check_gate_uses_pre_computed_verdict_if_present(tmp_path):
    """If eval_report.json already carries gate_verdict, we should trust it.

    This lets `evaluate_run` compute the verdict once and downstream tooling
    read it without re-running the rules.
    """
    outputs = _mk_outputs(tmp_path, {
        "sceneP": {
            "morph_summary": {"centroid_drift_mean": 0.02},
            "gate_verdict": {  # pre-baked; deliberately marked as fail to
                               # detect if the CLI recomputed vs. respected.
                "scene": "sceneP", "status": "fail",
                "checks": [], "n_pass": 0, "n_warn": 0, "n_fail": 1,
                "n_skip": 0, "n_missing": 0,
            },
        }
    })
    cfg = _mk_gate_cfg(tmp_path)
    r = _run(["--outputs", str(outputs), "--gate-config", str(cfg), "--json"])
    data = json.loads(r.stdout)
    assert data["scenes"][0]["status"] == "fail"
    assert r.returncode == 1


# ---------------------------------------------------------------------------
# Build21 — --baseline flag
# ---------------------------------------------------------------------------


def _mk_baseline_cfg(tmp_path: Path, scenes: dict) -> Path:
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps({"snapshot_build": "Test", "scenes": scenes}))
    return p


def test_baseline_regress_exits_one(tmp_path):
    outputs = _mk_outputs(tmp_path, {
        # drift baseline 0.03 → now 0.15 → well beyond 2.5×tol → regress
        "sceneR": {"morph_summary": {"centroid_drift_mean": 0.15}},
    })
    cfg = _mk_gate_cfg(tmp_path)
    base = _mk_baseline_cfg(tmp_path, {
        "sceneR": {"morph_summary.centroid_drift_mean": 0.03},
    })
    r = _run(["--outputs", str(outputs), "--gate-config", str(cfg),
              "--baseline", "--baseline-config", str(base)])
    # gate: 0.15 > fail_above 0.08 → fail anyway → exit 1 (which also catches
    # regress). To isolate regress-only, use a scene with drift under gate but
    # over baseline tolerance:
    assert r.returncode == 1


def test_baseline_regress_only_still_fails(tmp_path):
    """Drift 0.05 → still under gate warn 0.05 (needs > 0.05) but 5× baseline
    → baseline regress → exit 1 even without gate fail."""
    outputs = _mk_outputs(tmp_path, {
        "sceneR": {"morph_summary": {"centroid_drift_mean": 0.05}},
    })
    cfg = _mk_gate_cfg(tmp_path)
    base = _mk_baseline_cfg(tmp_path, {
        "sceneR": {"morph_summary.centroid_drift_mean": 0.01},
    })
    # First confirm without --baseline it passes (0.05 not > 0.05 warn)
    r_no_base = _run(["--outputs", str(outputs), "--gate-config", str(cfg)])
    assert r_no_base.returncode == 0
    # With --baseline: 0.05 - 0.01 = 0.04; tol = max(0.01, 0.20*0.01) = 0.01;
    # 2.5*0.01 = 0.025; 0.04 > 0.025 → regress
    r = _run(["--outputs", str(outputs), "--gate-config", str(cfg),
              "--baseline", "--baseline-config", str(base), "--json"])
    assert r.returncode == 1
    data = json.loads(r.stdout)
    bv = data["scenes"][0]["baseline_verdict"]
    assert bv["status"] == "regress"


def test_baseline_improve_does_not_fail(tmp_path):
    """drift 0.02 vs baseline 0.05 → improve → CLI must exit 0."""
    outputs = _mk_outputs(tmp_path, {
        "sceneI": {"morph_summary": {"centroid_drift_mean": 0.02}},
    })
    cfg = _mk_gate_cfg(tmp_path)
    base = _mk_baseline_cfg(tmp_path, {
        "sceneI": {"morph_summary.centroid_drift_mean": 0.05},
    })
    r = _run(["--outputs", str(outputs), "--gate-config", str(cfg),
              "--baseline", "--baseline-config", str(base), "--json"])
    assert r.returncode == 0
    data = json.loads(r.stdout)
    bv = data["scenes"][0]["baseline_verdict"]
    assert bv["status"] in ("ok", "improve", "skip")   # tolerance-dependent


def test_baseline_missing_scene_does_not_fail(tmp_path):
    """A scene not in the baseline file → missing_baseline, not regress."""
    outputs = _mk_outputs(tmp_path, {
        "sceneNew": {"morph_summary": {"centroid_drift_mean": 0.02}},
    })
    cfg = _mk_gate_cfg(tmp_path)
    base = _mk_baseline_cfg(tmp_path, {})  # empty
    r = _run(["--outputs", str(outputs), "--gate-config", str(cfg),
              "--baseline", "--baseline-config", str(base), "--json"])
    assert r.returncode == 0
    data = json.loads(r.stdout)
    bv = data["scenes"][0]["baseline_verdict"]
    assert bv["status"] == "missing_baseline"
