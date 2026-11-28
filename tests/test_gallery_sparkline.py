"""Tests for core.gallery_sparkline (Build25).

Focus on the pure SVG builder + the SPARKLINE_METRICS constant. Wiring into
`scripts/build_gallery.py` is covered by test_build_gallery.py.
"""

from __future__ import annotations

import pytest

from core.gallery_sparkline import (
    SPARKLINE_METRICS,
    build_sparkline_svg,
    sparkline_rows_for_scene,
)


# ---------------------------------------------------------------------------
# build_sparkline_svg
# ---------------------------------------------------------------------------


def _rows(values, tags=None, current_idx=-1):
    """Convenience: build metric_trend-shaped rows from a list of values."""
    tags = tags or [f"B{i+1}" for i in range(len(values))]
    out = []
    for i, (t, v) in enumerate(zip(tags, values)):
        out.append({
            "build_tag": t,
            "value": v,
            "is_current": (i == current_idx if current_idx >= 0
                           else i == len(values) - 1),
            "delta_from_prev": None,
            "delta_pct": None,
        })
    return out


def test_svg_empty_when_less_than_two_points():
    assert build_sparkline_svg([]) == ""
    assert build_sparkline_svg(_rows([0.02])) == ""


def test_svg_empty_when_all_values_none():
    rows = [
        {"build_tag": "B1", "value": None, "is_current": False},
        {"build_tag": "B2", "value": None, "is_current": True},
    ]
    assert build_sparkline_svg(rows) == ""


def test_svg_polyline_covers_scaled_extent():
    """Values [0.02, 0.03, 0.04]: first point at y_max (below), last at y_min
    (above) because value scaling flips y (SVG origin is top-left)."""
    svg = build_sparkline_svg(_rows([0.02, 0.03, 0.04]))
    assert "<polyline" in svg and "points=" in svg
    # 3 pts × "x,y " tokens
    points_frag = svg.split('points="', 1)[1].split('"', 1)[0]
    assert len(points_frag.split(" ")) == 3
    # Min value → largest y (near height=18 - padding). Max value → smallest y.
    xs_ys = [tuple(float(x) for x in p.split(",")) for p in points_frag.split(" ")]
    assert xs_ys[0][1] > xs_ys[-1][1]  # first below last
    # x monotonically increases
    assert xs_ys[0][0] < xs_ys[1][0] < xs_ys[2][0]


def test_svg_constant_values_draws_flat_line():
    """All same values → flat mid-line, still emits <polyline> (stability is
    itself a signal — better than dropping the chip)."""
    svg = build_sparkline_svg(_rows([0.03, 0.03, 0.03]))
    assert "<polyline" in svg
    points_frag = svg.split('points="', 1)[1].split('"', 1)[0]
    ys = [float(p.split(",")[1]) for p in points_frag.split(" ")]
    assert len(set(round(y, 1) for y in ys)) == 1  # all identical y


def test_svg_title_lists_build_tags_and_values():
    """SVG <title> is the browser hover tooltip — must include every build."""
    svg = build_sparkline_svg(
        _rows([0.020, 0.024, 0.028], tags=["Build21", "Build22", "Build25"])
    )
    # <title>Build21: 0.02\nBuild22: 0.024\nBuild25 *: 0.028</title>
    title = svg.split("<title>", 1)[1].split("</title>", 1)[0]
    assert "Build21" in title
    assert "Build22" in title
    assert "Build25" in title
    # current gets a "*" marker
    assert "Build25 *" in title
    # values formatted with 4 sig figs
    assert "0.02" in title and "0.024" in title and "0.028" in title


def test_svg_current_dot_has_current_class():
    svg = build_sparkline_svg(_rows([0.02, 0.03]))
    assert '<circle class="current-dot"' in svg


def test_svg_last_dot_when_not_current():
    """If the last row's is_current is False (weird but possible when caller
    passes --no-current history), the dot uses `last-dot`, not `current-dot`."""
    rows = [
        {"build_tag": "B1", "value": 0.02, "is_current": False},
        {"build_tag": "B2", "value": 0.03, "is_current": False},
    ]
    svg = build_sparkline_svg(rows)
    assert 'class="last-dot"' in svg
    assert 'current-dot' not in svg


def test_svg_direction_maps_to_class():
    """direction hints color via CSS class — no color hardcoded in SVG."""
    svg_hi = build_sparkline_svg(_rows([0.02, 0.03]),
                                 direction="higher_worse")
    svg_lo = build_sparkline_svg(_rows([0.02, 0.03]),
                                 direction="lower_worse")
    assert "dir-higher_worse" in svg_hi
    assert "dir-lower_worse" in svg_lo
    # Neutral fallback
    svg_n = build_sparkline_svg(_rows([0.02, 0.03]))
    assert "dir-neutral" in svg_n


def test_svg_skips_none_values_but_keeps_span():
    """A None in the middle should be dropped (not crash / not treated as 0)."""
    rows = [
        {"build_tag": "B1", "value": 0.02, "is_current": False},
        {"build_tag": "B2", "value": None, "is_current": False},
        {"build_tag": "B3", "value": 0.04, "is_current": True},
    ]
    svg = build_sparkline_svg(rows)
    # 2 real points → still valid sparkline
    assert "<polyline" in svg
    points_frag = svg.split('points="', 1)[1].split('"', 1)[0]
    assert len(points_frag.split(" ")) == 2
    # Only tags with real values appear in the title
    title = svg.split("<title>", 1)[1].split("</title>", 1)[0]
    assert "B1" in title and "B3" in title
    assert "B2" not in title  # dropped, not "B2: None"


# ---------------------------------------------------------------------------
# SPARKLINE_METRICS registry
# ---------------------------------------------------------------------------


def test_sparkline_metrics_shape():
    """Each entry must have metric/label/direction — build_gallery relies on it."""
    assert isinstance(SPARKLINE_METRICS, list)
    assert len(SPARKLINE_METRICS) >= 1
    for spec in SPARKLINE_METRICS:
        assert set(spec.keys()) >= {"metric", "label", "direction"}
        assert isinstance(spec["metric"], str) and "." in spec["metric"]
        assert spec["direction"] in {"higher_worse", "lower_worse", "neutral"}


def test_sparkline_metrics_covers_pointcount_ratio_min():
    """Build26 addition — regressions in pointcount_ratio_min should show up on
    gallery cards alongside drift/seam Δ. Kept as a distinct sanity check so
    the removal of this metric fails loudly."""
    keys = {spec["metric"] for spec in SPARKLINE_METRICS}
    assert "morph_summary.pointcount_ratio_min" in keys
    spec = next(s for s in SPARKLINE_METRICS
                if s["metric"] == "morph_summary.pointcount_ratio_min")
    assert spec["direction"] == "lower_worse"


# ---------------------------------------------------------------------------
# sparkline_rows_for_scene (thin wrapper over baseline_history.metric_trend)
# ---------------------------------------------------------------------------


def test_sparkline_rows_for_scene_empty_history():
    assert sparkline_rows_for_scene([], "any") == {}
    assert sparkline_rows_for_scene(None, "any") == {}


def test_sparkline_rows_for_scene_returns_all_registered_metrics(tmp_path):
    """Even if a metric is absent in every snapshot, the key is present with
    an empty (or all-None-value) rows list — the SVG builder decides to
    render nothing."""
    from core.baseline_history import HistorySnapshot
    snap = HistorySnapshot(
        path=tmp_path / "fake.json",
        build_tag="B1",
        timestamp=0.0,
        is_current=False,
        scenes={"scene_a": {"morph_summary.centroid_drift_mean": 0.02}},
    )
    out = sparkline_rows_for_scene([snap], "scene_a")
    keys = set(out.keys())
    assert keys == {spec["metric"] for spec in SPARKLINE_METRICS}
    # value came through for the metric we did seed
    drift_rows = out["morph_summary.centroid_drift_mean"]
    assert drift_rows[0]["value"] == 0.02
    # other metric has value=None (scene didn't record it)
    seam_rows = out["seam_signals.seam_delta_median"]
    assert seam_rows[0]["value"] is None
