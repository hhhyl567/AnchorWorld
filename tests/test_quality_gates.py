"""Tests for core.quality_gates — synthetic report dicts feeding pass/warn/fail."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.quality_gates import (
    GateVerdict,
    MetricCheck,
    evaluate_report,
    load_gate_config,
)


BASE_CFG = {
    "default": {
        "morph_summary.centroid_drift_mean":  {"warn_above": 0.05, "fail_above": 0.08},
        "morph_summary.pointcount_ratio_min": {"warn_below": 0.55, "fail_below": 0.35},
        "seam_signals.seam_delta_median":     {"warn_above": 0.50, "fail_above": 2.00},
    },
    "per_scene": {
        "synthetic_skip":  {"_skip_all": True},
        "no_seam":         {"seam_signals.seam_delta_median": {"_skip": True}},
    },
}


def _report(**morph_and_seam):
    """Small helper — build a fake report with only the fields under test."""
    return {
        "morph_summary": {
            "centroid_drift_mean": morph_and_seam.get("drift", 0.02),
            "pointcount_ratio_min": morph_and_seam.get("pcr_min", 0.9),
        },
        "seam_signals": {
            "seam_delta_median": morph_and_seam.get("seam", -1.5),
        },
    }


def test_all_metrics_within_range_returns_pass():
    v = evaluate_report("build19_scene", _report(), BASE_CFG)
    assert v.status == "pass"
    assert v.n_fail == 0 and v.n_warn == 0
    # Every default rule should have produced one check
    assert v.n_pass == len(BASE_CFG["default"])


def test_warn_bumps_verdict_status_to_warn():
    v = evaluate_report("s", _report(drift=0.06), BASE_CFG)  # 0.06 > warn 0.05
    assert v.status == "warn"
    assert v.n_warn == 1 and v.n_fail == 0


def test_fail_bumps_verdict_status_to_fail_and_dominates_warns():
    v = evaluate_report("s", _report(drift=0.09, pcr_min=0.40), BASE_CFG)
    # drift → fail (>0.08); pcr_min 0.40 in [0.35, 0.55] → warn
    assert v.status == "fail"
    assert v.n_fail == 1 and v.n_warn == 1


def test_worst_threshold_wins_when_both_above_and_below_present():
    # pointcount_ratio_mean has both directions in the real config; simulate here
    cfg = {
        "default": {
            "m.foo": {"warn_above": 1.0, "fail_above": 2.0, "warn_below": -1.0}
        },
    }
    v = evaluate_report("s", {"m": {"foo": 2.5}}, cfg)  # > fail_above
    assert v.checks[0].status == "fail"
    v2 = evaluate_report("s", {"m": {"foo": -1.5}}, cfg)  # < warn_below
    assert v2.checks[0].status == "warn"


def test_missing_metric_is_missing_not_fail():
    v = evaluate_report("s", {"morph_summary": {}}, BASE_CFG)
    # every default rule points at a field we didn't provide
    assert v.n_missing == len(BASE_CFG["default"])
    assert v.n_fail == 0 and v.n_warn == 0
    # nothing to say → skip
    assert v.status == "skip"


def test_scene_skip_all_short_circuits():
    v = evaluate_report("synthetic_skip", _report(drift=0.09, pcr_min=0.10, seam=5.0), BASE_CFG)
    assert v.status == "skip"
    assert not v.checks  # no per-metric detail when whole scene is skipped


def test_per_scene_skip_one_metric_only():
    v = evaluate_report("no_seam", _report(seam=5.0), BASE_CFG)  # 5.0 would be fail
    seam_checks = [c for c in v.checks if c.metric == "seam_signals.seam_delta_median"]
    assert seam_checks and seam_checks[0].status == "skip"
    # other metrics still pass, so overall = pass
    assert v.status == "pass"


def test_load_gate_config_missing_file_returns_empty(tmp_path):
    cfg = load_gate_config(tmp_path / "does-not-exist.json")
    assert cfg == {"default": {}, "per_scene": {}}


def test_load_gate_config_real_shipped_file_is_valid():
    """The checked-in configs/quality_gates.json must parse and hit all
    expected keys. Regression barrier — a typo in the config file would
    silently disable gates otherwise."""
    root = Path(__file__).resolve().parent.parent
    cfg = load_gate_config(root / "configs" / "quality_gates.json")
    assert "default" in cfg and cfg["default"], "default section missing/empty"
    # 5 metrics we currently gate on
    expected = {
        "morph_summary.centroid_drift_mean",
        "morph_summary.centroid_drift_max",
        "morph_summary.pointcount_ratio_min",
        "morph_summary.pointcount_ratio_mean",
        "seam_signals.seam_delta_median",
    }
    assert expected.issubset(set(cfg["default"].keys()))


def test_verdict_to_dict_is_json_serializable():
    v = evaluate_report("s", _report(), BASE_CFG)
    # Must survive a json round-trip — the gallery inlines this into HTML.
    js = json.dumps(v.to_dict())
    round = json.loads(js)
    assert round["status"] == "pass"
    assert isinstance(round["checks"], list)
