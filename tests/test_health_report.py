"""Tests for scripts/health_report.py (Build27).

Verifies the CLI wrapper + rendered markdown / JSON payload:
- Overall / Gate / Baseline sections mirror summarize_manifest counts
- Worst tables surface regressions in magnitude order (via Build27 sort)
- Trend rows filter to metrics that actually have data
- --no-history omits Trend + Snapshots
- JSON payload carries the same numbers markdown does
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "health_report.py"

sys.path.insert(0, str(ROOT))
from scripts.health_report import (  # noqa: E402
    build_report,
    render_json,
    render_markdown,
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _write_manifest(gallery_dir: Path, scenes: list[dict]) -> Path:
    """Emulate build_gallery output: manifest.json with summary + scenes."""
    gallery_dir.mkdir(parents=True, exist_ok=True)
    from core.health_summary import summarize_manifest
    manifest = {
        "outputs_dir": str(gallery_dir.parent),
        "n_scenes": len(scenes),
        "summary": summarize_manifest(scenes),
        "scenes": scenes,
    }
    p = gallery_dir / "manifest.json"
    p.write_text(json.dumps(manifest))
    return p


def _write_baseline(path: Path, build: str, scenes: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"snapshot_build": build, "scenes": scenes}))


def _scene(name, gate="pass", base="ok", *, gate_worst=None, base_worst=None):
    es = {"gate_verdict": {"status": gate},
          "baseline_verdict": {"status": base}}
    if gate_worst is not None:
        es["gate_worst"] = gate_worst
    if base_worst is not None:
        es["baseline_worst"] = base_worst
    return {"name": name, "eval_summary": es}


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, cwd=str(ROOT),
    )


# ---------------------------------------------------------------------------
# build_report — pure function
# ---------------------------------------------------------------------------


def test_report_uses_manifest_summary_when_present(tmp_path):
    gallery = tmp_path / "gallery"
    _write_manifest(gallery, [_scene("a"), _scene("b", gate="warn")])
    summary, trend, hist = build_report(
        gallery_dir=gallery,
        history_dir=tmp_path / "missing",
        baseline_path=None,
        include_history=False,
        sparkline_metrics=None,
        title="t", sub=None,
    )
    assert summary["n_scenes"] == 2
    assert summary["gate"]["pass"] == 1
    assert summary["gate"]["warn"] == 1
    assert trend == []
    assert hist == []


def test_report_recomputes_summary_when_manifest_missing_summary(tmp_path):
    """Older manifests (pre-Build26) don't have top-level `summary`; we should
    still recompute from scenes[] rather than blowing up."""
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    (gallery / "manifest.json").write_text(json.dumps({
        "scenes": [_scene("solo", gate="fail",
                          gate_worst={"metric": "m", "value": 3.0})]
    }))
    summary, _, _ = build_report(
        gallery_dir=gallery,
        history_dir=tmp_path / "missing",
        baseline_path=None,
        include_history=False,
        sparkline_metrics=None,
        title="t", sub=None,
    )
    assert summary["gate"]["fail"] == 1
    assert summary["gate_worst"][0]["name"] == "solo"


def test_report_trend_rows_from_history(tmp_path):
    gallery = tmp_path / "gallery"
    _write_manifest(gallery, [_scene("scene1")])
    hist = tmp_path / "hist"
    hist.mkdir()
    _write_baseline(hist / "B1-20260101T000000.json", "B1", {
        "scene1": {"morph_summary.centroid_drift_mean": 0.02}})
    _write_baseline(hist / "B2-20260201T000000.json", "B2", {
        "scene1": {"morph_summary.centroid_drift_mean": 0.05}})
    _, trend, snaps = build_report(
        gallery_dir=gallery,
        history_dir=hist,
        baseline_path=None,
        include_history=True,
        sparkline_metrics=["morph_summary.centroid_drift_mean"],
        title="t", sub=None,
    )
    assert len(snaps) == 2
    assert len(trend) == 1
    row = trend[0]
    assert row["scene"] == "scene1"
    assert row["n_points"] == 2
    # 2 points, monotonically increasing → last bar > first bar
    assert row["sparkline"] and row["sparkline"][0] != row["sparkline"][-1]


def test_report_trend_skips_metric_with_no_data(tmp_path):
    """A metric that no snapshot carries must be dropped, not rendered as `-`."""
    gallery = tmp_path / "gallery"
    _write_manifest(gallery, [_scene("scene1")])
    hist = tmp_path / "hist"
    hist.mkdir()
    _write_baseline(hist / "B1-20260101T000000.json", "B1", {
        "scene1": {"morph_summary.centroid_drift_mean": 0.02}})
    _write_baseline(hist / "B2-20260201T000000.json", "B2", {
        "scene1": {"morph_summary.centroid_drift_mean": 0.03}})
    _, trend, _ = build_report(
        gallery_dir=gallery, history_dir=hist, baseline_path=None,
        include_history=True,
        sparkline_metrics=["totally.unknown.metric"],
        title="t", sub=None,
    )
    assert trend == []


# ---------------------------------------------------------------------------
# markdown / json render
# ---------------------------------------------------------------------------


def test_markdown_has_all_top_sections():
    from core.health_summary import summarize_manifest
    summary = summarize_manifest([
        _scene("a", gate="pass", base="ok"),
        _scene("b", gate="warn", base="regress",
               gate_worst={"metric": "gm", "value": 1.5, "reason": "warn>t"},
               base_worst={"metric": "bm", "baseline": 0.1,
                           "current": 0.5, "delta": 0.4, "rel_delta": 4.0}),
    ])
    md = render_markdown(summary, trend_rows=[], hist_rows=[],
                         title="R", sub="sub")
    assert md.startswith("# R\n")
    assert "_sub_" in md
    for header in ("## Overall", "## Gate", "## Baseline", "## Worst"):
        assert header in md
    # gate rollup should be warn (1 warn > 0 fail)
    assert "⚠ warn" in md
    # regressor row content in worst table
    assert "`b`" in md and "`bm`" in md and "+400.0%" in md


def test_markdown_empty_worst_says_green():
    from core.health_summary import summarize_manifest
    summary = summarize_manifest([_scene("a")])
    md = render_markdown(summary, [], [], title="R", sub=None)
    assert "everything green" in md


def test_json_render_matches_summary():
    from core.health_summary import summarize_manifest
    summary = summarize_manifest([_scene("a"), _scene("b", gate="fail",
        gate_worst={"metric": "m", "value": 2.0})])
    payload = json.loads(render_json(summary, [], [],
                                     title="R", sub=None))
    assert payload["overall"]["gate"] == "fail"
    assert payload["summary"]["gate"]["fail"] == 1
    assert payload["summary"]["gate_worst"][0]["name"] == "b"


# ---------------------------------------------------------------------------
# CLI wrapper
# ---------------------------------------------------------------------------


def test_cli_markdown_stdout(tmp_path):
    gallery = tmp_path / "gallery"
    _write_manifest(gallery, [_scene("solo")])
    res = _run(["--gallery-dir", str(gallery), "--no-history",
                "--title", "smoke"])
    assert res.returncode == 0, res.stderr
    assert "# smoke" in res.stdout
    assert "## Overall" in res.stdout


def test_cli_json_out_file(tmp_path):
    gallery = tmp_path / "gallery"
    _write_manifest(gallery, [_scene("solo", gate="warn",
        gate_worst={"metric": "m", "value": 3.0})])
    out = tmp_path / "report.json"
    res = _run(["--gallery-dir", str(gallery), "--no-history",
                "--json", "--out", str(out)])
    assert res.returncode == 0, res.stderr
    payload = json.loads(out.read_text())
    assert payload["overall"]["gate"] == "warn"
    assert payload["summary"]["gate_worst"][0]["metric"] == "m"


def test_cli_no_history_omits_snapshot_section(tmp_path):
    gallery = tmp_path / "gallery"
    _write_manifest(gallery, [_scene("solo")])
    res = _run(["--gallery-dir", str(gallery), "--no-history"])
    assert res.returncode == 0, res.stderr
    assert "## Trend" not in res.stdout
    assert "## Snapshots" not in res.stdout


def test_cli_history_section_present(tmp_path):
    gallery = tmp_path / "gallery"
    _write_manifest(gallery, [_scene("scene1")])
    hist = tmp_path / "hist"
    hist.mkdir()
    _write_baseline(hist / "B1-20260101T000000.json", "B1",
                    {"scene1": {"morph_summary.centroid_drift_mean": 0.02}})
    cur = tmp_path / "cur.json"
    _write_baseline(cur, "B2",
                    {"scene1": {"morph_summary.centroid_drift_mean": 0.05}})
    res = _run(["--gallery-dir", str(gallery),
                "--history-dir", str(hist),
                "--baseline-path", str(cur),
                "--sparkline-metric", "morph_summary.centroid_drift_mean"])
    assert res.returncode == 0, res.stderr
    assert "## Trend" in res.stdout
    assert "## Snapshots" in res.stdout
    assert "`scene1`" in res.stdout
    assert "B1" in res.stdout and "B2" in res.stdout


def test_cli_missing_manifest_returns_empty_report(tmp_path):
    """If gallery/ has no manifest we should still emit a valid (empty) report,
    not crash — otherwise the CLI is unusable on a fresh clone."""
    res = _run(["--gallery-dir", str(tmp_path / "nope"),
                "--no-history", "--json"])
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["summary"]["n_scenes"] == 0
