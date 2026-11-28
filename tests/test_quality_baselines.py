"""Tests for core.quality_baselines — synthetic report vs baseline snapshots."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.quality_baselines import (
    BaselineDelta,
    BaselineVerdict,
    _resolve_metric_tol,
    compare_to_baseline,
    load_baseline_config,
)


# Gate config mirrors the shape shipped in configs/quality_gates.json —
# both directional metrics (only *_above) and bi-directional ones.
GATE_CFG = {
    "baseline_tolerance": {"abs_tol": 0.01, "rel_tol": 0.20, "regress_mult": 2.5},
    "default": {
        # higher = worse
        "morph_summary.centroid_drift_mean":  {"warn_above": 0.05, "fail_above": 0.08},
        "morph_summary.centroid_drift_max":   {"warn_above": 0.09, "fail_above": 0.15},
        # lower = worse
        "morph_summary.pointcount_ratio_min": {"warn_below": 0.55, "fail_below": 0.35},
        # both directions bad
        "morph_summary.pointcount_ratio_mean":{"warn_below": 0.70, "fail_below": 0.50,
                                               "warn_above": 1.60, "fail_above": 2.20},
        # higher = worse
        "seam_signals.seam_delta_median":     {"warn_above": 0.50, "fail_above": 2.00},
    },
    "per_scene": {
        "synthetic_skip":  {"_skip_all": True},
        "no_seam":         {"seam_signals.seam_delta_median": {"_skip": True}},
    },
}

BASELINE_CFG = {
    "snapshot_build": "TestBase",
    "scenes": {
        "sceneA": {
            "morph_summary.centroid_drift_mean": 0.03,
            "morph_summary.pointcount_ratio_min": 0.90,
            "morph_summary.pointcount_ratio_mean": 1.00,
            "seam_signals.seam_delta_median": -1.50,
            "total_points": 3_000_000,
        },
        "no_seam": {
            "morph_summary.centroid_drift_mean": 0.02,
        },
    },
}


def _report(**morph_and_seam):
    return {
        "morph_summary": {
            "centroid_drift_mean": morph_and_seam.get("drift", 0.03),
            "pointcount_ratio_min": morph_and_seam.get("pcr_min", 0.90),
            "pointcount_ratio_mean": morph_and_seam.get("pcr_mean", 1.00),
        },
        "seam_signals": {
            "seam_delta_median": morph_and_seam.get("seam", -1.50),
        },
        "total_points": morph_and_seam.get("total_points", 3_000_000),
    }


# ---------------------------------------------------------------------------
# happy paths
# ---------------------------------------------------------------------------


def test_report_matching_baseline_is_ok():
    v = compare_to_baseline("sceneA", _report(), BASELINE_CFG, GATE_CFG)
    assert v.status == "ok"
    assert v.n_regress == 0 and v.n_warn == 0
    # Every baseline metric should have produced one delta
    assert v.n_ok >= 4


def test_abs_tolerance_dominates_when_baseline_near_zero():
    # baseline 0.03; drift 0.041 → Δ=0.011 > abs_tol 0.01 → warn
    v = compare_to_baseline("sceneA", _report(drift=0.041), BASELINE_CFG, GATE_CFG)
    drift = [d for d in v.deltas
             if d.metric == "morph_summary.centroid_drift_mean"][0]
    assert drift.status == "warn"


def test_regress_when_delta_exceeds_regress_mult_tol():
    # baseline 0.03; drift 0.10 → Δ=0.07 > regress_mult(2.5)*max(abs_tol,rel*|0.03|)
    # tol = max(0.01, 0.20*0.03=0.006) = 0.01 → 2.5*0.01 = 0.025 → 0.07 > 0.025
    v = compare_to_baseline("sceneA", _report(drift=0.10), BASELINE_CFG, GATE_CFG)
    assert v.status == "regress"
    drift = [d for d in v.deltas
             if d.metric == "morph_summary.centroid_drift_mean"][0]
    assert drift.status == "regress"


def test_rel_tolerance_dominates_when_baseline_large():
    # baseline total_points 3_000_000; abs_tol = 0.01 useless here; rel = 20%
    # 3_600_000 → Δ=600_000 = 20% exactly of |base|, tol boundary → still ok
    v = compare_to_baseline("sceneA", _report(total_points=3_600_000),
                            BASELINE_CFG, GATE_CFG)
    # No gate rule for total_points → direction neutral; even if Δ>tol,
    # neutral direction should classify improve or ok (not regress).
    tp = [d for d in v.deltas if d.metric == "total_points"][0]
    assert tp.status in ("ok", "improve")


def test_neutral_direction_never_regresses():
    # total_points 6_000_000 = 2× baseline → tol=0.6M, Δ=3M >> tol
    # but no gate rule → neutral direction → improve, not regress
    v = compare_to_baseline("sceneA", _report(total_points=6_000_000),
                            BASELINE_CFG, GATE_CFG)
    tp = [d for d in v.deltas if d.metric == "total_points"][0]
    assert tp.status == "improve"
    assert v.n_regress == 0


# ---------------------------------------------------------------------------
# direction inference
# ---------------------------------------------------------------------------


def test_higher_worse_metric_drop_is_improve():
    # drift 0.005 baseline 0.03 → Δ=-0.025; direction=higher_worse; Δ<0 = improve
    v = compare_to_baseline("sceneA", _report(drift=0.005), BASELINE_CFG, GATE_CFG)
    drift = [d for d in v.deltas
             if d.metric == "morph_summary.centroid_drift_mean"][0]
    assert drift.status == "improve"
    assert drift.direction == "higher_worse"


def test_lower_worse_metric_drop_is_regress():
    # pcr_min baseline 0.90; new value 0.60 → Δ=-0.30; direction=lower_worse
    # tol = max(0.01, 0.20*0.90=0.18); |Δ|=0.30 > tol; > 2.5*0.18=0.45? no (0.30<0.45)
    # So warn, not regress
    v = compare_to_baseline("sceneA", _report(pcr_min=0.60), BASELINE_CFG, GATE_CFG)
    pcr = [d for d in v.deltas
           if d.metric == "morph_summary.pointcount_ratio_min"][0]
    assert pcr.status == "warn"
    assert pcr.direction == "lower_worse"


def test_both_directions_metric_triggers_either_way():
    # pcr_mean baseline 1.0; either direction beyond tol should regress
    # tol = max(0.01, 0.20*1.0=0.20); 2.5*0.20=0.50
    # Try 1.7 → Δ=0.7 → regress
    v = compare_to_baseline("sceneA", _report(pcr_mean=1.7), BASELINE_CFG, GATE_CFG)
    pcr = [d for d in v.deltas
           if d.metric == "morph_summary.pointcount_ratio_mean"][0]
    assert pcr.status == "regress"
    # Try 0.3 → Δ=-0.7 → regress too
    v2 = compare_to_baseline("sceneA", _report(pcr_mean=0.3), BASELINE_CFG, GATE_CFG)
    pcr2 = [d for d in v2.deltas
            if d.metric == "morph_summary.pointcount_ratio_mean"][0]
    assert pcr2.status == "regress"


# ---------------------------------------------------------------------------
# skip / missing paths
# ---------------------------------------------------------------------------


def test_scene_skip_all_short_circuits():
    v = compare_to_baseline("synthetic_skip", _report(drift=99.0),
                            BASELINE_CFG, GATE_CFG)
    assert v.status == "skip"
    assert not v.deltas


def test_per_scene_skip_single_metric():
    v = compare_to_baseline("no_seam", _report(seam=99.0),
                            BASELINE_CFG, GATE_CFG)
    seam = [d for d in v.deltas
            if d.metric == "seam_signals.seam_delta_median"]
    assert seam and seam[0].status == "skip"
    # scene not "regress" because seam was skipped
    assert v.status != "regress"


def test_missing_baseline_scene_returns_missing_baseline_status():
    v = compare_to_baseline("never_snapshotted", _report(),
                            BASELINE_CFG, GATE_CFG)
    assert v.status == "missing_baseline"
    assert v.n_missing == 1


def test_missing_baseline_metric_flags_missing_not_regress():
    # baseline has centroid_drift_mean but not centroid_drift_max
    report = _report()
    report["morph_summary"]["centroid_drift_max"] = 0.5   # would be gate fail
    v = compare_to_baseline("sceneA", report, BASELINE_CFG, GATE_CFG)
    # centroid_drift_max is a gate default → gets missing_baseline
    max_check = [d for d in v.deltas
                 if d.metric == "morph_summary.centroid_drift_max"]
    assert max_check and max_check[0].status == "missing_baseline"
    # missing_baseline alone should NOT flip overall to regress
    assert v.status != "regress"


# ---------------------------------------------------------------------------
# config / IO
# ---------------------------------------------------------------------------


def test_load_baseline_config_missing_file_returns_empty(tmp_path):
    cfg = load_baseline_config(tmp_path / "does-not-exist.json")
    assert cfg == {"scenes": {}}


def test_load_baseline_config_shipped_file_parses():
    root = Path(__file__).resolve().parent.parent
    cfg = load_baseline_config(root / "configs" / "quality_baselines.json")
    assert "scenes" in cfg
    assert isinstance(cfg["scenes"], dict)
    # Real scenes present in Build20 snapshot
    assert "3x3_images" in cfg["scenes"]


def test_verdict_to_dict_json_roundtrip():
    v = compare_to_baseline("sceneA", _report(drift=0.10), BASELINE_CFG, GATE_CFG)
    js = json.dumps(v.to_dict())
    round_trip = json.loads(js)
    assert round_trip["status"] == v.status
    assert isinstance(round_trip["deltas"], list)


def test_gate_baseline_tolerance_override_via_gate_config():
    # Same scene, but a much stricter abs_tol=1e-9 flips a tiny Δ to regress.
    strict = dict(GATE_CFG)
    strict["baseline_tolerance"] = {"abs_tol": 1e-9, "rel_tol": 1e-9, "regress_mult": 1.0}
    v = compare_to_baseline("sceneA", _report(drift=0.031),  # baseline 0.030
                            BASELINE_CFG, strict)
    # 0.031 - 0.030 = 0.001 > 1e-9 * 1.0  → regress
    drift = [d for d in v.deltas
             if d.metric == "morph_summary.centroid_drift_mean"][0]
    assert drift.status == "regress"


def test_worst_delta_selected_by_severity():
    # drift → regress (0.03 → 0.10); pcr_min → warn (0.90 → 0.60)
    v = compare_to_baseline("sceneA", _report(drift=0.10, pcr_min=0.60),
                            BASELINE_CFG, GATE_CFG)
    assert v.worst is not None
    assert v.worst.status == "regress"
    assert v.worst.metric == "morph_summary.centroid_drift_mean"


# ---------------------------------------------------------------------------
# Build22 — per-metric tolerance overrides
# ---------------------------------------------------------------------------


def test_resolve_metric_tol_falls_through_all_layers():
    # No overrides anywhere → hardcoded fallback wins.
    abs_t, rel_t, rmult = _resolve_metric_tol(
        "any", {}, {}, abs_override=None, rel_override=None, rmult_override=None)
    assert (abs_t, rel_t, rmult) == (0.01, 0.20, 2.5)


def test_resolve_metric_tol_global_defaults_apply():
    tol_cfg = {"abs_tol": 0.02, "rel_tol": 0.30, "regress_mult": 3.0}
    abs_t, rel_t, rmult = _resolve_metric_tol(
        "any", tol_cfg, {}, abs_override=None, rel_override=None, rmult_override=None)
    assert (abs_t, rel_t, rmult) == (0.02, 0.30, 3.0)


def test_resolve_metric_tol_global_per_metric_overrides():
    tol_cfg = {
        "abs_tol": 0.01, "rel_tol": 0.20, "regress_mult": 2.5,
        "per_metric": {"morph_summary.centroid_drift_mean":
                       {"abs_tol": 0.001, "regress_mult": 1.0}},
    }
    abs_t, rel_t, rmult = _resolve_metric_tol(
        "morph_summary.centroid_drift_mean", tol_cfg, {},
        abs_override=None, rel_override=None, rmult_override=None)
    # abs_tol / regress_mult overridden; rel_tol falls back to default
    assert abs_t == 0.001
    assert rel_t == 0.20
    assert rmult == 1.0


def test_resolve_metric_tol_scene_beats_global_per_metric():
    tol_cfg = {
        "abs_tol": 0.01, "rel_tol": 0.20, "regress_mult": 2.5,
        "per_metric": {"drift": {"abs_tol": 0.001}},
    }
    scene_rules = {"drift": {"_baseline_tol": {"abs_tol": 0.5}}}
    abs_t, _, _ = _resolve_metric_tol(
        "drift", tol_cfg, scene_rules,
        abs_override=None, rel_override=None, rmult_override=None)
    assert abs_t == 0.5  # scene layer wins over global per_metric


def test_resolve_metric_tol_explicit_kwargs_always_win():
    tol_cfg = {"per_metric": {"drift": {"abs_tol": 0.001}}}
    scene_rules = {"drift": {"_baseline_tol": {"abs_tol": 0.5}}}
    abs_t, _, _ = _resolve_metric_tol(
        "drift", tol_cfg, scene_rules,
        abs_override=99.0, rel_override=None, rmult_override=None)
    assert abs_t == 99.0


def test_per_metric_stricter_tol_flips_ok_to_regress():
    # Same delta that was 'ok' in the default config becomes 'regress' when
    # per_metric.abs_tol=1e-6, rel_tol=1e-6, regress_mult=1.
    stricter = {
        **GATE_CFG,
        "baseline_tolerance": {
            "abs_tol": 0.01, "rel_tol": 0.20, "regress_mult": 2.5,
            "per_metric": {"morph_summary.centroid_drift_mean":
                           {"abs_tol": 1e-6, "rel_tol": 1e-6,
                            "regress_mult": 1.0}},
        },
    }
    # baseline 0.03 → drift 0.031 (Δ=0.001);
    # tol = max(1e-6, 1e-6*0.03) = 1e-6; |Δ| >> tol*regress_mult → regress
    v = compare_to_baseline("sceneA", _report(drift=0.031),
                            BASELINE_CFG, stricter)
    drift = [d for d in v.deltas
             if d.metric == "morph_summary.centroid_drift_mean"][0]
    assert drift.status == "regress"
    # Other metrics still governed by the default tol → should be ok
    others = [d for d in v.deltas
              if d.metric != "morph_summary.centroid_drift_mean"
              and d.status not in ("skip", "missing_baseline",
                                   "missing_current")]
    for d in others:
        assert d.status in ("ok", "improve")


def test_per_scene_per_metric_baseline_tol_wins_over_global():
    # Global per_metric says drift is very lenient; sceneA overrides it strict.
    cfg = {
        **GATE_CFG,
        "baseline_tolerance": {
            "abs_tol": 0.01, "rel_tol": 0.20, "regress_mult": 2.5,
            "per_metric": {"morph_summary.centroid_drift_mean":
                           {"abs_tol": 10.0, "rel_tol": 10.0}},  # lenient
        },
        "per_scene": {
            **GATE_CFG["per_scene"],
            "sceneA": {"morph_summary.centroid_drift_mean":
                       {"_baseline_tol": {"abs_tol": 1e-6,
                                          "rel_tol": 1e-6,
                                          "regress_mult": 1.0}}},
        },
    }
    # Same Δ that would be swallowed globally is caught for sceneA.
    v = compare_to_baseline("sceneA", _report(drift=0.033),
                            BASELINE_CFG, cfg)
    drift = [d for d in v.deltas
             if d.metric == "morph_summary.centroid_drift_mean"][0]
    assert drift.status == "regress"


def test_partial_per_metric_override_falls_through_missing_keys():
    # Override only abs_tol; rel_tol and regress_mult should keep the defaults.
    cfg = {
        **GATE_CFG,
        "baseline_tolerance": {
            "abs_tol": 0.01, "rel_tol": 0.20, "regress_mult": 2.5,
            "per_metric": {"morph_summary.pointcount_ratio_min":
                           {"abs_tol": 1e-9}},  # only this key
        },
    }
    # baseline 0.90, new 0.60 → Δ=-0.30
    # After override: abs=1e-9, rel=0.20 default → tol=max(1e-9, 0.20*0.90)=0.18
    # |Δ|=0.30 > 0.18 (warn) but < 2.5*0.18=0.45 → warn (same as before override)
    v = compare_to_baseline("sceneA", _report(pcr_min=0.60), BASELINE_CFG, cfg)
    pcr = [d for d in v.deltas
           if d.metric == "morph_summary.pointcount_ratio_min"][0]
    assert pcr.status == "warn"


# ---------------------------------------------------------------------------
# Build23 — tolerance provenance surfaced on every scored BaselineDelta
# ---------------------------------------------------------------------------


def test_resolve_metric_tol_with_source_all_default():
    tol_cfg = {"abs_tol": 0.02, "rel_tol": 0.30, "regress_mult": 3.0}
    abs_t, rel_t, rmult, src = _resolve_metric_tol(
        "any", tol_cfg, {},
        abs_override=None, rel_override=None, rmult_override=None,
        with_source=True)
    assert (abs_t, rel_t, rmult) == (0.02, 0.30, 3.0)
    assert src == {"abs_tol": "default", "rel_tol": "default",
                   "regress_mult": "default"}


def test_resolve_metric_tol_with_source_hardcoded_fallback():
    # No baseline_tolerance defaults at all → every knob comes from the
    # hardcoded fallback pair (0.01, 0.20, 2.5).
    _, _, _, src = _resolve_metric_tol(
        "any", {}, {},
        abs_override=None, rel_override=None, rmult_override=None,
        with_source=True)
    assert src == {"abs_tol": "fallback", "rel_tol": "fallback",
                   "regress_mult": "fallback"}


def test_resolve_metric_tol_with_source_mixed_layers():
    tol_cfg = {
        "abs_tol": 0.01, "rel_tol": 0.20, "regress_mult": 2.5,
        "per_metric": {"m": {"abs_tol": 0.5}},  # only abs_tol via per_metric
    }
    scene_rules = {"m": {"_baseline_tol": {"rel_tol": 0.9}}}  # scene supplies rel
    _, _, _, src = _resolve_metric_tol(
        "m", tol_cfg, scene_rules,
        abs_override=None, rel_override=None, rmult_override=99.0,
        with_source=True)
    # abs from per_metric, rel from scene (highest layer), regress_mult from kwarg
    assert src == {"abs_tol": "per_metric", "rel_tol": "scene",
                   "regress_mult": "kwarg"}


def test_compare_to_baseline_stamps_tol_source_on_deltas():
    # Configure so drift has a per_metric override and seam has a scene override.
    cfg = {
        **GATE_CFG,
        "baseline_tolerance": {
            "abs_tol": 0.01, "rel_tol": 0.20, "regress_mult": 2.5,
            "per_metric": {
                "morph_summary.centroid_drift_mean": {"abs_tol": 0.02},
            },
        },
        "per_scene": {
            **GATE_CFG["per_scene"],
            "sceneA": {
                "seam_signals.seam_delta_median":
                    {"_baseline_tol": {"rel_tol": 0.9}},
            },
        },
    }
    v = compare_to_baseline("sceneA", _report(), BASELINE_CFG, cfg)
    by_metric = {d.metric: d for d in v.deltas if d.status not in
                 ("skip", "missing_baseline", "missing_current")}
    drift_src = by_metric["morph_summary.centroid_drift_mean"].tol_source
    assert drift_src is not None
    assert drift_src["abs_tol"] == "per_metric"
    assert drift_src["rel_tol"] == "default"
    assert drift_src["regress_mult"] == "default"
    seam_src = by_metric["seam_signals.seam_delta_median"].tol_source
    assert seam_src["rel_tol"] == "scene"
    assert seam_src["abs_tol"] == "default"
    # Non-overridden metric still gets a source dict (all default).
    pcr_src = by_metric["morph_summary.pointcount_ratio_min"].tol_source
    assert pcr_src == {"abs_tol": "default", "rel_tol": "default",
                       "regress_mult": "default"}


def test_skip_and_missing_deltas_have_no_tol_source():
    # Per-scene _skip on seam → status skip → tol_source should stay None
    # (nothing was scored so there's no provenance to report).
    v = compare_to_baseline("no_seam", _report(), BASELINE_CFG, GATE_CFG)
    seam = [d for d in v.deltas
            if d.metric == "seam_signals.seam_delta_median"][0]
    assert seam.status == "skip"
    assert seam.tol_source is None
    # Missing-baseline metric likewise.
    report = _report()
    report["morph_summary"]["centroid_drift_max"] = 0.5
    v2 = compare_to_baseline("sceneA", report, BASELINE_CFG, GATE_CFG)
    mb = [d for d in v2.deltas
          if d.metric == "morph_summary.centroid_drift_max"][0]
    assert mb.status == "missing_baseline"
    assert mb.tol_source is None


def test_tol_source_survives_verdict_to_dict_roundtrip():
    v = compare_to_baseline("sceneA", _report(drift=0.10), BASELINE_CFG, GATE_CFG)
    js = json.dumps(v.to_dict())
    rt = json.loads(js)
    scored = [d for d in rt["deltas"] if d.get("tol_source") is not None]
    assert scored, "at least one delta should carry provenance"
    for d in scored:
        for k in ("abs_tol", "rel_tol", "regress_mult"):
            assert d["tol_source"][k] in (
                "kwarg", "scene", "per_metric", "default", "fallback")
