"""Tests for core.baseline_history + scripts/baseline_trend.py (Build24).

Covers:
- update_baseline.py --archive round-trip (idempotent naming; content preserved)
- load_history: sort order, current-vs-archive tagging, malformed-name fallback
- metric_trend: value extraction + delta / delta_pct math + missing values
- baseline_trend CLI: --list-scenes / --list-metrics / --scene[/--metric] JSON
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
UPDATE_SCRIPT = ROOT / "scripts" / "update_baseline.py"
TREND_SCRIPT = ROOT / "scripts" / "baseline_trend.py"

# Import from repo
sys.path.insert(0, str(ROOT))
from core.baseline_history import (  # noqa: E402
    HistorySnapshot,
    list_metrics,
    list_scenes,
    load_history,
    metric_trend,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _sample_report(drift: float = 0.024) -> dict:
    return {
        "grid": [3, 3],
        "total_points": 4108224,
        "morph_summary": {
            "num_morph_tiles": 5,
            "centroid_drift_mean": drift,
            "centroid_drift_max": 0.041,
            "pointcount_ratio_min": 0.66,
            "pointcount_ratio_mean": 1.14,
        },
        "seam_signals": {
            "seam_delta_median": -4.5,
            "num_seam_points": 180420,
        },
        "gate_verdict": {"status": "pass"},
    }


def _mk_outputs(tmp_path: Path, scenes: dict) -> Path:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    for name, report in scenes.items():
        d = out / name
        d.mkdir()
        (d / "eval_report.json").write_text(json.dumps(report))
    return out


def _mk_baseline(path: Path, build: str, scenes: dict, mtime: float | None = None):
    payload = {"snapshot_build": build, "scenes": scenes}
    path.write_text(json.dumps(payload))
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def _run_update(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(UPDATE_SCRIPT), *args],
        capture_output=True, text=True, cwd=str(ROOT),
    )


def _run_trend(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TREND_SCRIPT), *args],
        capture_output=True, text=True, cwd=str(ROOT),
    )


# ---------------------------------------------------------------------------
# core.baseline_history
# ---------------------------------------------------------------------------


def test_load_history_empty_dir_only_current(tmp_path):
    hdir = tmp_path / "history"  # does not exist
    cur = tmp_path / "current.json"
    _mk_baseline(cur, "BuildX", {"s": {"m": 1.0}})
    snaps = load_history(hdir, cur)
    assert len(snaps) == 1
    assert snaps[0].is_current is True
    assert snaps[0].build_tag == "BuildX"
    assert snaps[0].scenes == {"s": {"m": 1.0}}


def test_load_history_no_current(tmp_path):
    hdir = tmp_path / "history"
    hdir.mkdir()
    old = hdir / "Build21-20260701T120000.json"
    _mk_baseline(old, "Build21", {"s": {"m": 0.5}})
    snaps = load_history(hdir, current_path=None)
    assert len(snaps) == 1
    assert snaps[0].is_current is False
    assert snaps[0].build_tag == "Build21"


def test_load_history_sort_and_current_last(tmp_path):
    hdir = tmp_path / "history"
    hdir.mkdir()
    # two archives + one current, all with distinct ts encoded in filename
    _mk_baseline(hdir / "Build20-20260601T090000.json",
                 "Build20", {"s": {"m": 0.1}})
    _mk_baseline(hdir / "Build21-20260701T090000.json",
                 "Build21", {"s": {"m": 0.2}})
    cur = tmp_path / "current.json"
    _mk_baseline(cur, "Build24", {"s": {"m": 0.4}})
    # current gets the newest mtime
    os.utime(cur, (time.time(), time.time()))
    snaps = load_history(hdir, cur)
    tags = [s.build_tag for s in snaps]
    assert tags == ["Build20", "Build21", "Build24"]
    assert [s.is_current for s in snaps] == [False, False, True]


def test_load_history_malformed_name_fallback(tmp_path):
    hdir = tmp_path / "history"
    hdir.mkdir()
    weird = hdir / "manual-snapshot.json"
    _mk_baseline(weird, "Manual", {"s": {"m": 3.0}})
    snaps = load_history(hdir, current_path=None)
    assert len(snaps) == 1
    # build_tag inside the JSON wins over the mangled filename
    assert snaps[0].build_tag == "Manual"
    assert snaps[0].scenes == {"s": {"m": 3.0}}


def test_metric_trend_values_and_deltas(tmp_path):
    hdir = tmp_path / "history"
    hdir.mkdir()
    _mk_baseline(hdir / "B1-20260101T000000.json",
                 "B1", {"a": {"m": 0.10}})
    _mk_baseline(hdir / "B2-20260201T000000.json",
                 "B2", {"a": {"m": 0.15}})
    _mk_baseline(hdir / "B3-20260301T000000.json",
                 "B3", {"a": {}})  # metric missing
    _mk_baseline(hdir / "B4-20260401T000000.json",
                 "B4", {"a": {"m": 0.12}})
    snaps = load_history(hdir, current_path=None)
    rows = metric_trend(snaps, "a", "m")
    assert [r["value"] for r in rows] == [0.10, 0.15, None, 0.12]
    # delta_from_prev threads through the non-null chain
    assert rows[0]["delta_from_prev"] is None
    assert rows[1]["delta_from_prev"] == pytest.approx(0.05)
    assert rows[1]["delta_pct"] == pytest.approx(0.5)
    # B3 has no value; delta stays None
    assert rows[2]["delta_from_prev"] is None
    # B4 diffs against the last non-null (B2 = 0.15), not against None
    assert rows[3]["delta_from_prev"] == pytest.approx(-0.03)


def test_list_scenes_and_metrics_across_snapshots(tmp_path):
    hdir = tmp_path / "history"
    hdir.mkdir()
    _mk_baseline(hdir / "B1-20260101T000000.json",
                 "B1", {"a": {"m1": 1.0}, "b": {"m2": 2.0}})
    _mk_baseline(hdir / "B2-20260201T000000.json",
                 "B2", {"a": {"m1": 1.5, "m3": 3.0}})
    snaps = load_history(hdir, current_path=None)
    assert list_scenes(snaps) == ["a", "b"]
    assert list_metrics(snaps) == ["m1", "m2", "m3"]
    assert list_metrics(snaps, scene="a") == ["m1", "m3"]
    assert list_metrics(snaps, scene="b") == ["m2"]


def test_list_metrics_ignores_non_scalar(tmp_path):
    hdir = tmp_path / "history"
    hdir.mkdir()
    _mk_baseline(hdir / "B1-20260101T000000.json", "B1",
                 {"a": {"m1": 1.0, "grid": [3, 3], "gate_status": "pass"}})
    snaps = load_history(hdir, current_path=None)
    assert list_metrics(snaps, scene="a") == ["m1"]


# ---------------------------------------------------------------------------
# scripts/update_baseline.py --archive
# ---------------------------------------------------------------------------


def test_archive_flag_copies_previous_baseline(tmp_path):
    outputs = _mk_outputs(tmp_path, {"scene_a": _sample_report(drift=0.030)})
    out_path = tmp_path / "baseline.json"
    hdir = tmp_path / "history"
    # seed an existing baseline that should get archived on next run
    _mk_baseline(out_path, "BuildOld", {"scene_a": {"total_points": 42}})
    r = _run_update(["--outputs", str(outputs), "--out", str(out_path),
                     "--build", "BuildNew", "--archive",
                     "--archive-dir", str(hdir)])
    assert r.returncode == 0, r.stderr
    # new file overwritten with BuildNew content
    new = json.loads(out_path.read_text())
    assert new["snapshot_build"] == "BuildNew"
    assert new["scenes"]["scene_a"]["morph_summary.centroid_drift_mean"] == 0.030
    # archive dir contains one file named BuildOld-*.json
    archives = sorted(hdir.iterdir())
    assert len(archives) == 1
    assert archives[0].name.startswith("BuildOld-")
    assert archives[0].name.endswith(".json")
    archived = json.loads(archives[0].read_text())
    assert archived["snapshot_build"] == "BuildOld"
    assert archived["scenes"]["scene_a"]["total_points"] == 42


def test_archive_first_run_no_previous_ok(tmp_path):
    outputs = _mk_outputs(tmp_path, {"scene_a": _sample_report()})
    out_path = tmp_path / "baseline.json"  # doesn't exist yet
    hdir = tmp_path / "history"
    r = _run_update(["--outputs", str(outputs), "--out", str(out_path),
                     "--build", "First", "--archive",
                     "--archive-dir", str(hdir)])
    assert r.returncode == 0, r.stderr
    assert out_path.exists()
    # no archive was written because there was nothing to archive
    assert not hdir.exists() or list(hdir.iterdir()) == []


def test_archive_same_second_gets_seq_suffix(tmp_path):
    """Two archives with the same mtime + tag should coexist via _<seq> suffix."""
    outputs = _mk_outputs(tmp_path, {"scene_a": _sample_report()})
    out_path = tmp_path / "baseline.json"
    hdir = tmp_path / "history"
    fixed_ts = time.time() - 3600
    # Same tag + same mtime → identical archive base name → seq suffix path exercised
    _mk_baseline(out_path, "BuildOld", {"scene_a": {"m": 1}}, mtime=fixed_ts)
    r1 = _run_update(["--outputs", str(outputs), "--out", str(out_path),
                      "--build", "B1", "--archive",
                      "--archive-dir", str(hdir)])
    assert r1.returncode == 0, r1.stderr
    # Rewrite with the same tag + same mtime so the next archive collides
    _mk_baseline(out_path, "BuildOld", {"scene_a": {"m": 2}}, mtime=fixed_ts)
    r2 = _run_update(["--outputs", str(outputs), "--out", str(out_path),
                      "--build", "B2", "--archive",
                      "--archive-dir", str(hdir)])
    assert r2.returncode == 0, r2.stderr
    names = sorted(p.name for p in hdir.iterdir())
    assert len(names) == 2
    # one plain, one with _2 suffix
    assert any("_2.json" in n for n in names)


def test_archive_dry_run_no_files(tmp_path):
    outputs = _mk_outputs(tmp_path, {"scene_a": _sample_report()})
    out_path = tmp_path / "baseline.json"
    hdir = tmp_path / "history"
    _mk_baseline(out_path, "BuildOld", {"scene_a": {"m": 1}})
    r = _run_update(["--outputs", str(outputs), "--out", str(out_path),
                     "--build", "New", "--archive",
                     "--archive-dir", str(hdir), "--dry-run"])
    assert r.returncode == 0, r.stderr
    assert "dry-run" in r.stdout
    # dry-run must not archive
    assert not hdir.exists() or list(hdir.iterdir()) == []
    # dry-run must not overwrite
    assert json.loads(out_path.read_text())["snapshot_build"] == "BuildOld"


# ---------------------------------------------------------------------------
# scripts/baseline_trend.py
# ---------------------------------------------------------------------------


def _seed_trend_history(tmp_path: Path) -> tuple[Path, Path]:
    hdir = tmp_path / "history"
    hdir.mkdir()
    _mk_baseline(hdir / "B1-20260101T000000.json", "B1",
                 {"3x3_images": {
                     "morph_summary.centroid_drift_mean": 0.020,
                     "seam_signals.seam_delta_median": -4.0,
                 }})
    _mk_baseline(hdir / "B2-20260201T000000.json", "B2",
                 {"3x3_images": {
                     "morph_summary.centroid_drift_mean": 0.024,
                     "seam_signals.seam_delta_median": -4.5,
                 }})
    cur = tmp_path / "current.json"
    _mk_baseline(cur, "B3",
                 {"3x3_images": {
                     "morph_summary.centroid_drift_mean": 0.028,
                     "seam_signals.seam_delta_median": -4.6,
                 }})
    return hdir, cur


def test_trend_cli_list_scenes(tmp_path):
    hdir, cur = _seed_trend_history(tmp_path)
    r = _run_trend(["--history-dir", str(hdir), "--current", str(cur),
                    "--list-scenes", "--json"])
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    assert payload["scenes"] == ["3x3_images"]


def test_trend_cli_metric_json(tmp_path):
    hdir, cur = _seed_trend_history(tmp_path)
    r = _run_trend(["--history-dir", str(hdir), "--current", str(cur),
                    "--scene", "3x3_images",
                    "--metric", "morph_summary.centroid_drift_mean",
                    "--json"])
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    assert payload["scene"] == "3x3_images"
    assert payload["metric"] == "morph_summary.centroid_drift_mean"
    hist = payload["history"]
    assert [row["value"] for row in hist] == [0.020, 0.024, 0.028]
    assert hist[-1]["is_current"] is True
    # delta chain
    assert hist[1]["delta_from_prev"] == pytest.approx(0.004)
    assert hist[2]["delta_from_prev"] == pytest.approx(0.004)


def test_trend_cli_scene_all_metrics(tmp_path):
    hdir, cur = _seed_trend_history(tmp_path)
    r = _run_trend(["--history-dir", str(hdir), "--current", str(cur),
                    "--scene", "3x3_images", "--json"])
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    assert set(payload["metrics"].keys()) == {
        "morph_summary.centroid_drift_mean",
        "seam_signals.seam_delta_median",
    }
    snaps = payload["snapshots"]
    assert [s["build_tag"] for s in snaps] == ["B1", "B2", "B3"]
    assert snaps[-1]["is_current"] is True


def test_trend_cli_no_history_exits_nonzero(tmp_path):
    hdir = tmp_path / "empty_history"  # doesn't exist
    cur = tmp_path / "missing.json"    # doesn't exist
    r = _run_trend(["--history-dir", str(hdir), "--current", str(cur),
                    "--scene", "anything"])
    assert r.returncode == 2
    assert "no snapshots" in r.stderr


def test_trend_cli_missing_scene_arg(tmp_path):
    hdir, cur = _seed_trend_history(tmp_path)
    r = _run_trend(["--history-dir", str(hdir), "--current", str(cur)])
    assert r.returncode == 2
    assert "--scene" in r.stderr


def test_trend_cli_no_current_flag(tmp_path):
    hdir, cur = _seed_trend_history(tmp_path)
    r = _run_trend(["--history-dir", str(hdir), "--current", str(cur),
                    "--scene", "3x3_images",
                    "--metric", "morph_summary.centroid_drift_mean",
                    "--no-current", "--json"])
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    assert [row["value"] for row in payload["history"]] == [0.020, 0.024]
    assert all(row["is_current"] is False for row in payload["history"])


# ---------------------------------------------------------------------------
# end-to-end: update --archive → trend picks it up
# ---------------------------------------------------------------------------


def test_end_to_end_archive_and_trend(tmp_path):
    """Two update runs with --archive produce a history the CLI can read."""
    outputs1 = _mk_outputs(tmp_path / "run1",
                           {"scene_a": _sample_report(drift=0.020)})
    outputs2 = _mk_outputs(tmp_path / "run2",
                           {"scene_a": _sample_report(drift=0.028)})
    baseline_path = tmp_path / "baseline.json"
    hdir = tmp_path / "history"

    # first run — no previous baseline, nothing to archive
    r1 = _run_update(["--outputs", str(outputs1), "--out", str(baseline_path),
                      "--build", "BuildOne", "--archive",
                      "--archive-dir", str(hdir)])
    assert r1.returncode == 0, r1.stderr
    # Set an older mtime so the second run's archive filename gets a distinct ts
    old_ts = time.time() - 3600
    os.utime(baseline_path, (old_ts, old_ts))

    # second run — previous baseline gets archived
    r2 = _run_update(["--outputs", str(outputs2), "--out", str(baseline_path),
                      "--build", "BuildTwo", "--archive",
                      "--archive-dir", str(hdir)])
    assert r2.returncode == 0, r2.stderr

    # Trend CLI should see one archived snapshot + the current one
    r3 = _run_trend(["--history-dir", str(hdir),
                     "--current", str(baseline_path),
                     "--scene", "scene_a",
                     "--metric", "morph_summary.centroid_drift_mean",
                     "--json"])
    assert r3.returncode == 0, r3.stderr
    payload = json.loads(r3.stdout)
    values = [row["value"] for row in payload["history"]]
    assert values == [0.020, 0.028]
    assert payload["history"][-1]["is_current"] is True
    assert payload["history"][-1]["build_tag"] == "BuildTwo"


# ---------------------------------------------------------------------------
# Build26: --sparkline / --summary
# ---------------------------------------------------------------------------


def test_trend_cli_sparkline_text_row(tmp_path):
    """--sparkline prints a `trend: <bars>` line before the value table."""
    hdir = tmp_path / "history"
    hdir.mkdir()
    _mk_baseline(hdir / "B1-20260101T000000.json",
                 "B1", {"scene_a": {"morph_summary.centroid_drift_mean": 0.020}})
    _mk_baseline(hdir / "B2-20260201T000000.json",
                 "B2", {"scene_a": {"morph_summary.centroid_drift_mean": 0.024}})
    _mk_baseline(hdir / "B3-20260301T000000.json",
                 "B3", {"scene_a": {"morph_summary.centroid_drift_mean": 0.030}})
    r = _run_trend(["--history-dir", str(hdir), "--no-current",
                    "--scene", "scene_a",
                    "--metric", "morph_summary.centroid_drift_mean",
                    "--sparkline"])
    assert r.returncode == 0, r.stderr
    # The block-bar ramp characters land on stdout — at least one block char.
    assert "trend:" in r.stdout
    # first < middle < last → last bar is the tallest (▇ or █)
    assert any(ch in r.stdout for ch in "▆▇█")


def test_trend_cli_sparkline_json_field(tmp_path):
    """--json --sparkline exposes a `sparkline` string alongside history."""
    hdir = tmp_path / "history"
    hdir.mkdir()
    _mk_baseline(hdir / "B1-20260101T000000.json",
                 "B1", {"scene_a": {"morph_summary.centroid_drift_mean": 0.020}})
    _mk_baseline(hdir / "B2-20260201T000000.json",
                 "B2", {"scene_a": {"morph_summary.centroid_drift_mean": 0.024}})
    r = _run_trend(["--history-dir", str(hdir), "--no-current",
                    "--scene", "scene_a",
                    "--metric", "morph_summary.centroid_drift_mean",
                    "--sparkline", "--json"])
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    assert "sparkline" in payload
    assert len(payload["sparkline"]) == 2   # one bar per data point


def test_trend_cli_summary_text(tmp_path):
    """--summary prints one row per snapshot with counters."""
    hdir = tmp_path / "history"
    hdir.mkdir()
    _mk_baseline(hdir / "B1-20260101T000000.json",
                 "B1", {"scene_a": {"morph_summary.centroid_drift_mean": 0.020,
                                    "gate_status": "pass"},
                        "scene_b": {"gate_status": "skip"}})
    _mk_baseline(hdir / "B2-20260201T000000.json",
                 "B2", {"scene_a": {"morph_summary.centroid_drift_mean": 0.024,
                                    "gate_status": "pass"}})
    r = _run_trend(["--history-dir", str(hdir), "--no-current", "--summary"])
    assert r.returncode == 0, r.stderr
    assert "B1" in r.stdout and "B2" in r.stdout
    # header + separator + 2 data rows
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    assert any(l.startswith("build ") for l in lines)
    assert sum(1 for l in lines if l.startswith("B")) >= 2


def test_trend_cli_summary_json(tmp_path):
    hdir = tmp_path / "history"
    hdir.mkdir()
    _mk_baseline(hdir / "B1-20260101T000000.json",
                 "B1", {"scene_a": {"morph_summary.centroid_drift_mean": 0.020,
                                    "gate_status": "pass"}})
    r = _run_trend(["--history-dir", str(hdir), "--no-current",
                    "--summary", "--json"])
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    assert "snapshots" in payload
    assert len(payload["snapshots"]) == 1
    row = payload["snapshots"][0]
    assert row["build_tag"] == "B1"
    assert row["n_scenes"] == 1
    assert row["n_metrics"] == 1
    assert row["n_scenes_pass"] == 1
