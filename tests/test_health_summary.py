"""Tests for core.health_summary (Build26).

Covers:
- summarize_manifest: counters across gate/baseline verdicts, unknown handling,
  worst-list truncation and ordering.
- overall_gate_status / overall_baseline_status rollups.
- summarize_history: per-snapshot metric+scene counters.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.baseline_history import HistorySnapshot
from core.health_summary import (
    overall_baseline_status,
    overall_gate_status,
    summarize_history,
    summarize_manifest,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _card(name, gate=None, base=None, gate_worst=None, base_worst=None):
    """Build a manifest scene entry with just enough shape."""
    es = {}
    if gate is not None:
        es["gate_verdict"] = {"status": gate}
    if base is not None:
        es["baseline_verdict"] = {"status": base}
    if gate_worst is not None:
        es["gate_worst"] = gate_worst
    if base_worst is not None:
        es["baseline_worst"] = base_worst
    return {"name": name, "eval_summary": es}


# ---------------------------------------------------------------------------
# summarize_manifest
# ---------------------------------------------------------------------------


def test_summarize_manifest_empty():
    s = summarize_manifest([])
    assert s["n_scenes"] == 0
    assert s["gate"] == {"pass": 0, "warn": 0, "fail": 0, "skip": 0,
                        "missing": 0, "unknown": 0}
    assert s["baseline"]["ok"] == 0
    assert s["gate_worst"] == []
    assert s["baseline_worst"] == []


def test_summarize_manifest_counts_gate_and_baseline():
    cards = [
        _card("a", gate="pass", base="ok"),
        _card("b", gate="warn", base="ok"),
        _card("c", gate="fail", base="regress"),
        _card("d", gate="skip", base="skip"),
        _card("e", gate="pass", base="improve"),
    ]
    s = summarize_manifest(cards)
    assert s["n_scenes"] == 5
    assert s["gate"]["pass"] == 2
    assert s["gate"]["warn"] == 1
    assert s["gate"]["fail"] == 1
    assert s["gate"]["skip"] == 1
    assert s["baseline"]["ok"] == 2
    assert s["baseline"]["regress"] == 1
    assert s["baseline"]["skip"] == 1
    assert s["baseline"]["improve"] == 1


def test_summarize_manifest_unknown_when_missing():
    """A card without eval_summary/gate_verdict falls into unknown, not
    silently dropped."""
    cards = [{"name": "x"}, _card("y", gate="pass", base="ok")]
    s = summarize_manifest(cards)
    assert s["gate"]["unknown"] == 1
    assert s["baseline"]["unknown"] == 1
    assert s["n_scenes"] == 2


def test_summarize_manifest_worst_only_warn_or_worse():
    """Pass/skip cards must not appear in the gate_worst list."""
    cards = [
        _card("ok1", gate="pass"),
        _card("bad", gate="fail",
              gate_worst={"metric": "m", "value": 9.9, "reason": "boom"}),
        _card("warn1", gate="warn",
              gate_worst={"metric": "m2", "value": 1.5}),
    ]
    s = summarize_manifest(cards)
    names = [w["name"] for w in s["gate_worst"]]
    assert "ok1" not in names
    assert names[0] == "bad"      # fail ranks above warn
    assert names[1] == "warn1"


def test_summarize_manifest_worst_truncates_to_five():
    """More than 5 failing scenes → list capped."""
    cards = [_card(f"s{i}", gate="fail",
                   gate_worst={"metric": "m"}) for i in range(8)]
    s = summarize_manifest(cards)
    assert len(s["gate_worst"]) == 5


# Build27: within one status bucket, order by regression magnitude so the
# worst regressor floats to the top even when scenes are alphabetically after
# it. Status still wins the first comparison.
def test_summarize_manifest_baseline_worst_sorted_by_magnitude():
    cards = [
        _card("aaa", base="regress", base_worst={
            "metric": "m", "delta": 0.01, "rel_delta": 0.2}),
        _card("zzz", base="regress", base_worst={
            "metric": "m", "delta": 0.5, "rel_delta": 5.0}),
        _card("mmm", base="regress", base_worst={
            "metric": "m", "delta": 0.05, "rel_delta": 1.0}),
    ]
    s = summarize_manifest(cards)
    names = [w["name"] for w in s["baseline_worst"]]
    # zzz (rel 5×) > mmm (rel 1×) > aaa (rel 0.2×) — name order breaks ties only.
    assert names == ["zzz", "mmm", "aaa"]


def test_summarize_manifest_baseline_worst_status_still_wins():
    """Magnitude is a tiebreaker within status, not across it."""
    cards = [
        _card("warn_big", base="warn", base_worst={
            "metric": "m", "delta": 999.0, "rel_delta": 999.0}),
        _card("regress_tiny", base="regress", base_worst={
            "metric": "m", "delta": 0.001, "rel_delta": 0.01}),
    ]
    s = summarize_manifest(cards)
    assert [w["name"] for w in s["baseline_worst"]] == \
        ["regress_tiny", "warn_big"]


def test_summarize_manifest_baseline_worst_missing_delta_treated_as_zero():
    """A worst dict without delta/rel_delta must not crash the sort."""
    cards = [
        _card("hasdelta", base="regress", base_worst={
            "metric": "m", "delta": 0.4, "rel_delta": 1.0}),
        _card("nodata", base="regress", base_worst={"metric": "m"}),
    ]
    s = summarize_manifest(cards)
    names = [w["name"] for w in s["baseline_worst"]]
    assert names[0] == "hasdelta"    # non-zero magnitude ranks above zero
    assert set(names) == {"hasdelta", "nodata"}


def test_summarize_manifest_gate_worst_sorted_by_value():
    """Same status → larger |value| ranks higher."""
    cards = [
        _card("small", gate="fail", gate_worst={"metric": "m", "value": 0.01}),
        _card("big", gate="fail", gate_worst={"metric": "m", "value": 10.0}),
    ]
    s = summarize_manifest(cards)
    assert [w["name"] for w in s["gate_worst"]] == ["big", "small"]


def test_summarize_manifest_baseline_worst_carries_delta():
    """baseline_worst rows must forward the metric/current/delta so the banner
    tooltip can render them without a second lookup."""
    cards = [_card("bad", base="regress", base_worst={
        "metric": "morph_summary.centroid_drift_mean",
        "baseline": 0.02, "current": 0.08, "delta": 0.06, "rel_delta": 3.0,
    })]
    s = summarize_manifest(cards)
    w = s["baseline_worst"][0]
    assert w["metric"] == "morph_summary.centroid_drift_mean"
    assert w["baseline"] == 0.02
    assert w["current"] == 0.08
    assert w["delta"] == 0.06


# ---------------------------------------------------------------------------
# overall rollups
# ---------------------------------------------------------------------------


def test_overall_gate_status_hierarchy():
    assert overall_gate_status(summarize_manifest([_card("a", gate="pass")])) == "pass"
    assert overall_gate_status(summarize_manifest([_card("a", gate="warn")])) == "warn"
    assert overall_gate_status(summarize_manifest([
        _card("a", gate="warn"), _card("b", gate="fail")])) == "fail"
    assert overall_gate_status(summarize_manifest([_card("a", gate="skip")])) == "skip"


def test_overall_baseline_status_regress_wins():
    assert overall_baseline_status(summarize_manifest(
        [_card("a", base="ok"), _card("b", base="regress")])) == "regress"
    assert overall_baseline_status(summarize_manifest(
        [_card("a", base="ok"), _card("b", base="warn")])) == "warn"
    assert overall_baseline_status(summarize_manifest(
        [_card("a", base="ok"), _card("b", base="improve")])) == "ok"
    # only improve, no ok → improve
    assert overall_baseline_status(summarize_manifest(
        [_card("a", base="improve")])) == "improve"


# ---------------------------------------------------------------------------
# summarize_history
# ---------------------------------------------------------------------------


def _snap(tag, ts, scenes, is_current=False):
    return HistorySnapshot(
        path=Path(f"/tmp/{tag}.json"),
        build_tag=tag, timestamp=ts, is_current=is_current, scenes=scenes,
    )


def test_summarize_history_empty():
    assert summarize_history([]) == []


def test_summarize_history_counts_scenes_and_metrics():
    hist = [
        _snap("B1", 100.0, {
            "sceneA": {"morph_summary.centroid_drift_mean": 0.02,
                       "seam_signals.seam_delta_median": -1.2,
                       "gate_status": "pass"},
            "sceneB": {"gate_status": "skip"},
        }),
        _snap("B2", 200.0, {
            "sceneA": {"morph_summary.centroid_drift_mean": 0.03,
                       "gate_status": "pass"},
        }, is_current=True),
    ]
    rows = summarize_history(hist)
    assert len(rows) == 2
    assert rows[0]["build_tag"] == "B1"
    assert rows[0]["n_scenes"] == 2
    assert rows[0]["n_metrics"] == 2       # only sceneA has numeric metrics
    assert rows[0]["n_scenes_pass"] == 1
    assert rows[0]["n_scenes_skip"] == 1
    assert rows[0]["is_current"] is False
    assert rows[1]["is_current"] is True
    assert rows[1]["n_metrics"] == 1
