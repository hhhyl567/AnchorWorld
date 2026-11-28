"""build_gallery.py tests — fake an outputs tree, check html + manifest.

No CUDA / no plyfile needed for the core paths; we monkeypatch _ply_stats to
avoid depending on plyfile installed in the test env (it *is* installed in
`smw`, but the test should stay standalone).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import build_gallery as bg


@pytest.fixture
def fake_outputs(tmp_path, monkeypatch):
    """Build a small fake outputs/ tree with 2 scenes."""
    root = tmp_path / "project"
    outputs = root / "outputs"
    (outputs / "sceneA").mkdir(parents=True)
    (outputs / "sceneB").mkdir(parents=True)

    # sceneA: full assets + poster + eval report
    (outputs / "sceneA" / "gaussians_scene.ply").write_bytes(b"PLY-A")
    (outputs / "sceneA" / "gaussians_scene.splat").write_bytes(b"S" * 2048)
    (outputs / "sceneA" / "orbit.mp4").write_bytes(b"MP4")
    (outputs / "sceneA" / "dolly_in.mp4").write_bytes(b"DOLLY")
    (outputs / "sceneA" / "poster.jpg").write_bytes(b"JPG")
    (outputs / "sceneA" / "eval_report.json").write_text(json.dumps({
        "grid": [3, 3],
        "total_points": 4_112_345,
        "k_histogram": {"1": 4, "2": 4, "4": 1},
        "timing_by_k": {"K=1": {"mean_s": 0.03}},
        "morph_summary": {
            "num_morph_tiles": 5,
            "centroid_drift_mean": 0.128,
            "centroid_drift_max": 0.31,
        },
        "per_tile": [{"x": 0, "y": 0}],  # deliberately big; must be stripped
    }))

    # sceneB: no orbit, no splat (must still list); no eval either
    (outputs / "sceneB" / "gaussians_scene.ply").write_bytes(b"PLY-B")

    # Stub ply stats to avoid plyfile dependency in tests
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (12345, 1.75))
    return root, outputs


def test_discover_finds_all_scenes(fake_outputs):
    root, outputs = fake_outputs
    gallery = root / "outputs" / "gallery"
    cards = bg.discover_scenes(outputs, gallery)
    names = sorted(c.name for c in cards)
    assert names == ["sceneA", "sceneB"]

    a = next(c for c in cards if c.name == "sceneA")
    b = next(c for c in cards if c.name == "sceneB")

    assert a.orbit_rel is not None and a.orbit_rel.endswith("orbit.mp4")
    assert a.splat_rel is not None
    assert a.poster_rel is not None and a.poster_rel.endswith("poster.jpg")
    assert a.n_gaussians == 12345
    assert a.bbox_size == 1.75
    # dolly extra picked up
    assert any(e["name"] == "dolly_in" for e in a.extra_videos)
    # eval summary attached and slim (no per_tile)
    assert a.eval_summary is not None
    assert a.eval_summary["total_points"] == 4_112_345
    assert a.eval_summary["k_histogram"]["4"] == 1
    assert "per_tile" not in a.eval_summary

    assert b.orbit_rel is None
    assert b.splat_rel is None
    assert b.poster_rel is None
    assert b.eval_summary is None


def test_build_gallery_writes_html_and_manifest(fake_outputs):
    root, outputs = fake_outputs
    gallery = root / "outputs" / "gallery"
    manifest = bg.build_gallery(str(outputs), str(gallery), str(root),
                                title="unit test gallery")
    assert manifest["n_scenes"] == 2

    html = (gallery / "index.html").read_text(encoding="utf-8")
    assert "unit test gallery" in html
    assert "sceneA" in html
    assert "sceneB" in html
    assert "orbit.mp4" in html
    # Poster attribute on the <video>
    assert "poster=" in html and "poster.jpg" in html
    # Open in Viewer link routes through the project-root-relative path
    assert "/viewer/index.html?asset=/outputs/sceneA/gaussians_scene.splat" in html
    # No orbit → placeholder for sceneB
    assert "no orbit.mp4" in html
    # Eval summary chunks visible for sceneA
    assert "K=1:4" in html and "K=4:1" in html
    assert "5 tiles" in html  # num_morph_tiles chunk
    assert "compare.html" in html  # header link to compare page

    parsed = json.loads((gallery / "manifest.json").read_text())
    assert parsed["n_scenes"] == 2
    assert parsed["scenes"][0]["name"] in {"sceneA", "sceneB"}
    # eval_summary round-trips through manifest
    scene_a = next(s for s in parsed["scenes"] if s["name"] == "sceneA")
    assert scene_a["eval_summary"]["total_points"] == 4_112_345


def test_gallery_skips_itself_if_inside_outputs(fake_outputs):
    """If gallery_dir sits under outputs_root, its own ply-less dir shouldn't crash the scan."""
    root, outputs = fake_outputs
    gallery = outputs / "gallery"  # nested
    manifest = bg.build_gallery(str(outputs), str(gallery), str(root))
    # still 2 real scenes, gallery dir doesn't have ply so it wouldn't match anyway
    assert manifest["n_scenes"] == 2


def test_viewer_url_uses_project_root_relative_asset(tmp_path):
    root = tmp_path / "proj"
    gallery = root / "outputs" / "gallery"
    gallery.mkdir(parents=True)
    splat = root / "outputs" / "sceneA" / "gaussians_scene.splat"
    splat.parent.mkdir(parents=True)
    splat.write_bytes(b"S")

    rel = "../sceneA/gaussians_scene.splat"  # relative to gallery/
    url = bg._viewer_url(gallery, root, rel)
    assert url == "/viewer/index.html?asset=/outputs/sceneA/gaussians_scene.splat"


def test_compare_page_inlines_scene_list(fake_outputs):
    root, outputs = fake_outputs
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(outputs), str(gallery), str(root),
                     title="cmp gallery")

    compare = (gallery / "compare.html").read_text(encoding="utf-8")
    assert "Compare two scenes" in compare
    assert "pick-left" in compare and "pick-right" in compare
    # Both scene names available in the inlined manifest
    assert '"sceneA"' in compare and '"sceneB"' in compare
    # Only .splat_rel / .ply_rel / name are inlined, not the full eval payload
    assert "eval_summary" not in compare
    # Back link
    assert "back to gallery" in compare
    # Camera-sync UI + JS glue present
    assert 'id="sync-cam"' in compare
    assert "smw:setCamera" in compare
    assert "smw:camera" in compare


def test_gallery_has_filter_controls_and_data_attrs(fake_outputs):
    """search / sort / filter row + per-card data-* attrs the client script reads."""
    root, outputs = fake_outputs
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(outputs), str(gallery), str(root),
                     title="filter test")

    idx = (gallery / "index.html").read_text(encoding="utf-8")
    # Header controls
    assert 'id="q"' in idx and 'id="sort"' in idx
    assert 'id="f-orbit"' in idx and 'id="f-morph"' in idx
    assert 'id="visible-count"' in idx
    # sceneA has orbit + morph tiles, sceneB has neither — verify the
    # data attrs make it into the card markup so the JS can actually filter.
    assert 'data-name="sceneA"' in idx
    assert 'data-has-orbit="1"' in idx
    assert 'data-has-orbit="0"' in idx
    # morph tile count from sceneA's eval report (5 morph tiles)
    assert 'data-morph="5"' in idx
    # n_gaussians (stubbed to 12345)
    assert 'data-n="12345"' in idx


def test_viewer_publishes_camera_and_accepts_setCamera():
    """viewer/index.html must broadcast camera state to parent (for compare.html)."""
    viewer_html = (Path(bg.__file__).parent.parent / "viewer" / "index.html").read_text(encoding="utf-8")
    # Publishes on each frame
    assert "'smw:camera'" in viewer_html or '"smw:camera"' in viewer_html
    assert "window.parent.postMessage" in viewer_html
    # Accepts parent-pushed camera
    assert "'smw:setCamera'" in viewer_html or '"smw:setCamera"' in viewer_html


def test_preset_videos_include_orbit_first(fake_outputs):
    """discover_scenes must put orbit first in preset_videos so the default
    chip / <video src> is orbit; then extras in filesystem order (sorted)."""
    root, outputs = fake_outputs
    gallery = root / "outputs" / "gallery"
    cards = bg.discover_scenes(outputs, gallery)
    a = next(c for c in cards if c.name == "sceneA")
    # sceneA has orbit + dolly → 2 presets, orbit first
    names = [p["name"] for p in a.preset_videos]
    assert names[0] == "orbit"
    assert "dolly_in" in names
    # sceneB has no orbit → empty
    b = next(c for c in cards if c.name == "sceneB")
    assert b.preset_videos == []


def test_gallery_renders_preset_chips(fake_outputs):
    """The chip row must be emitted for scenes with ≥2 mp4s, and each chip's
    data-src points at the mp4 the JS will swap into the <video>. Also verify
    the click handler is wired up in the inline script."""
    root, outputs = fake_outputs
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(outputs), str(gallery), str(root))
    idx = (gallery / "index.html").read_text(encoding="utf-8")

    # sceneA has orbit + dolly → chip row present, both chips emitted
    assert 'class="presets"' in idx
    assert 'class="chip active" data-src=' in idx  # orbit is default active
    assert 'data-src="../sceneA/orbit.mp4"' in idx
    assert 'data-src="../sceneA/dolly_in.mp4"' in idx
    # Chip label text
    assert ">orbit</span>" in idx
    assert ">dolly_in</span>" in idx
    # sceneB has 0 mp4s → no chip row for it
    # (can't easily assert absence per-card here; just make sure JS glue exists)
    assert "chip.dataset.src" in idx
    assert "video.setAttribute" in idx


def test_single_video_scene_has_no_chip_row(tmp_path, monkeypatch):
    """A scene with exactly one mp4 shouldn't render a chip row (nothing to
    switch to). Prevents visual clutter on one_tile-style pilot outputs."""
    root = tmp_path / "proj"
    outputs = root / "outputs" / "solo"
    outputs.mkdir(parents=True)
    (outputs / "gaussians_scene.ply").write_bytes(b"P")
    (outputs / "orbit.mp4").write_bytes(b"M")
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (1, 1.0))
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root))
    idx = (gallery / "index.html").read_text(encoding="utf-8")
    # There's still a video (orbit.mp4) but no chip row — check the specific
    # card doesn't have a `<div class="presets">` (JS glue can still appear).
    # We rely on the card being the only card here.
    card_start = idx.index('data-name="solo"')
    # Truncate to just this card (up to next card or end)
    card_end = idx.find('data-name="', card_start + 1)
    card_html = idx[card_start:card_end if card_end != -1 else None]
    assert 'class="presets"' not in card_html


def test_gallery_surfaces_seam_delta_chip(tmp_path, monkeypatch):
    """Build18: seam_signals from eval_report should render as a `seam Δ` chip
    on the card. Negative delta ≈ more feathered seam."""
    root = tmp_path / "proj"
    outputs = root / "outputs" / "seamy"
    outputs.mkdir(parents=True)
    (outputs / "gaussians_scene.ply").write_bytes(b"P")
    (outputs / "orbit.mp4").write_bytes(b"M")
    (outputs / "eval_report.json").write_text(json.dumps({
        "grid": [3, 3],
        "total_points": 100,
        "k_histogram": {"1": 4},
        "morph_summary": {"num_morph_tiles": 0},
        "seam_signals": {
            "num_seam_points": 42,
            "median_seam_opacity": -4.0,
            "median_global_opacity": 2.0,
            "seam_delta_median": -6.0,
        },
    }))
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (100, 1.0))
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root))
    idx = (gallery / "index.html").read_text(encoding="utf-8")
    assert "seam Δ" in idx
    # sign + two decimals ("-6.00")
    assert "-6.00" in idx
    # manifest round-trips the raw seam_signals too
    scenes = json.loads((gallery / "manifest.json").read_text())["scenes"]
    s = next(x for x in scenes if x["name"] == "seamy")
    assert s["eval_summary"]["seam_signals"]["seam_delta_median"] == -6.0


# --------------------------------------------------------------------------
# Build20 — gate verdict chip on cards
# --------------------------------------------------------------------------


def _write_gate_scene(root: Path, name: str, gate_status: str,
                     worst: dict | None = None) -> None:
    """Emit a minimal scene under root/outputs/<name>/ with a gate_verdict."""
    d = root / "outputs" / name
    d.mkdir(parents=True)
    (d / "gaussians_scene.ply").write_bytes(b"PLY")
    (d / "orbit.mp4").write_bytes(b"MP4")
    verdict = {"scene": name, "status": gate_status,
               "n_pass": 4, "n_warn": 0, "n_fail": 0,
               "n_skip": 0, "n_missing": 0, "checks": []}
    if worst:
        verdict["checks"] = [worst]
        if worst["status"] == "warn": verdict["n_warn"] = 1; verdict["n_pass"] = 3
        if worst["status"] == "fail": verdict["n_fail"] = 1; verdict["n_pass"] = 3
    (d / "eval_report.json").write_text(json.dumps({
        "grid": [3, 3],
        "morph_summary": {"num_morph_tiles": 5, "centroid_drift_mean": 0.03},
        "gate_verdict": verdict,
    }))


def test_gallery_renders_gate_chip_with_status_class(tmp_path, monkeypatch):
    """Each card must carry a gate chip whose CSS class matches its status,
    plus a data-gate attribute the header filter reads."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    _write_gate_scene(root, "good", "pass")
    _write_gate_scene(root, "regressed", "fail", worst={
        "metric": "morph_summary.centroid_drift_mean", "value": 0.20,
        "status": "fail", "threshold": {"fail_above": 0.08},
        "reason": "0.2000 > 0.08",
    })
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root))

    idx = (gallery / "index.html").read_text(encoding="utf-8")

    # Both status classes present, so CSS colors both chips
    assert "gate-pass" in idx
    assert "gate-fail" in idx

    # data-gate attribute makes filtering work client-side
    assert 'data-gate="pass"' in idx
    assert 'data-gate="fail"' in idx

    # Filter dropdown surfaced
    assert 'id="f-gate"' in idx
    assert ">✗ fail<" in idx or "✗ fail" in idx

    # Tooltip on the failing chip carries the worst metric string
    assert "0.2000 &gt; 0.08" in idx or "0.2000 > 0.08" in idx


def test_gallery_gate_chip_absent_when_no_verdict(tmp_path, monkeypatch):
    """Legacy scenes without gate_verdict should not get a gate chip."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    d = root / "outputs" / "legacy"
    d.mkdir(parents=True)
    (d / "gaussians_scene.ply").write_bytes(b"PLY")
    (d / "eval_report.json").write_text(json.dumps({
        "grid": [3, 3],
        "morph_summary": {"num_morph_tiles": 3, "centroid_drift_mean": 0.02},
        # no gate_verdict
    }))
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root))
    idx = (gallery / "index.html").read_text(encoding="utf-8")
    # No gate chip rendered in the card (CSS defs for .badge.gate-* still live
    # in the <style> block, so search for the badge-class *usage* form).
    assert 'class="badge gate gate-pass"' not in idx
    assert 'class="badge gate gate-fail"' not in idx
    # But data-gate present as empty so filter still works
    assert 'data-gate=""' in idx


# --------------------------------------------------------------------------
# Build21 — baseline delta chip on cards
# --------------------------------------------------------------------------


def _write_baseline_scene(root: Path, name: str, base_status: str,
                          worst: dict | None = None) -> None:
    """Emit a minimal scene under root/outputs/<name>/ with a baseline_verdict."""
    d = root / "outputs" / name
    d.mkdir(parents=True)
    (d / "gaussians_scene.ply").write_bytes(b"PLY")
    (d / "orbit.mp4").write_bytes(b"MP4")
    bv = {"scene": name, "status": base_status,
          "n_ok": 4, "n_warn": 0, "n_regress": 0,
          "n_improve": 0, "n_missing": 0, "n_skip": 0,
          "deltas": [], "worst": worst}
    if worst:
        s = worst["status"]
        if s == "warn":    bv["n_warn"] = 1; bv["n_ok"] = 3
        if s == "regress": bv["n_regress"] = 1; bv["n_ok"] = 3
        if s == "improve": bv["n_improve"] = 1; bv["n_ok"] = 3
    (d / "eval_report.json").write_text(json.dumps({
        "grid": [3, 3],
        "morph_summary": {"num_morph_tiles": 5, "centroid_drift_mean": 0.03},
        # Include a gate_verdict too so the card renders the gate chip alongside
        "gate_verdict": {"scene": name, "status": "pass",
                         "n_pass": 4, "n_warn": 0, "n_fail": 0,
                         "n_skip": 0, "n_missing": 0, "checks": []},
        "baseline_verdict": bv,
    }))


def test_gallery_renders_baseline_chip_with_status_class(tmp_path, monkeypatch):
    """Each card with a baseline_verdict must carry a Δbase chip whose CSS
    class matches its status, plus a data-baseline attr for filtering."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    _write_baseline_scene(root, "steady", "ok")
    _write_baseline_scene(root, "drifting", "regress", worst={
        "metric": "morph_summary.centroid_drift_mean",
        "baseline": 0.03, "current": 0.12,
        "delta": 0.09, "rel_delta": 3.0,
        "status": "regress", "direction": "higher_worse",
        "tol": 0.01, "reason": "|Δ|=0.09 > regress_mult(2.5)×tol(0.01)",
    })
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root))

    idx = (gallery / "index.html").read_text(encoding="utf-8")

    # Both status classes present, so CSS colors both chips
    assert "base-ok" in idx
    assert "base-regress" in idx

    # data-baseline attribute for the header filter
    assert 'data-baseline="ok"' in idx
    assert 'data-baseline="regress"' in idx

    # Filter dropdown surfaced
    assert 'id="f-baseline"' in idx

    # Tooltip on the regressing chip carries baseline→current + delta
    # (escaped HTML for the arrow may or may not apply — check both forms)
    assert "0.03" in idx and "0.12" in idx
    # Delta signed
    assert "+0.09" in idx or "+0.090" in idx


def test_gallery_baseline_chip_absent_when_no_verdict(tmp_path, monkeypatch):
    """Legacy scenes without baseline_verdict should not get a Δbase chip."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    d = root / "outputs" / "legacy"
    d.mkdir(parents=True)
    (d / "gaussians_scene.ply").write_bytes(b"PLY")
    (d / "eval_report.json").write_text(json.dumps({
        "grid": [3, 3],
        "morph_summary": {"num_morph_tiles": 3, "centroid_drift_mean": 0.02},
        "gate_verdict": {"scene": "legacy", "status": "pass",
                         "n_pass": 1, "n_warn": 0, "n_fail": 0,
                         "n_skip": 0, "n_missing": 0, "checks": []},
        # no baseline_verdict
    }))
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root))
    idx = (gallery / "index.html").read_text(encoding="utf-8")
    # No Δbase badge rendered in the card
    assert 'class="badge base base-ok"' not in idx
    assert 'class="badge base base-regress"' not in idx
    # data-baseline empty but present so filter never crashes
    assert 'data-baseline=""' in idx


# --------------------------------------------------------------------------
# Build23 — tolerance provenance surfaced in the Δbase chip tooltip
# --------------------------------------------------------------------------


def test_gallery_baseline_chip_tooltip_shows_non_default_tol_source(
        tmp_path, monkeypatch):
    """When a metric's tol came from a per_metric or scene override, the
    tooltip on its Δbase chip should call it out — that's the whole point of
    Build23's provenance plumbing."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    _write_baseline_scene(root, "seam_lenient", "warn", worst={
        "metric": "seam_signals.seam_delta_median",
        "baseline": -4.50, "current": -6.10,
        "delta": -1.60, "rel_delta": 0.355,
        "status": "warn", "direction": "higher_worse",
        "tol": 2.25, "reason": "|Δ|=1.60 > tol(2.25) ... actually within, kept for chip",
        # This is the Build23 addition — abs came from per_metric override,
        # rel from scene override, regress_mult still default.
        "tol_source": {"abs_tol": "per_metric", "rel_tol": "scene",
                       "regress_mult": "default"},
    })
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root))
    idx = (gallery / "index.html").read_text(encoding="utf-8")

    # tol value + provenance annotation both surfaced
    assert "tol=2.25" in idx
    assert "abs=per_metric" in idx
    assert "rel=scene" in idx
    assert "×=default" in idx  # regress_mult layer shown too


def test_gallery_baseline_chip_tooltip_omits_source_when_all_default(
        tmp_path, monkeypatch):
    """If every knob comes from the default layer, we skip the provenance
    annotation entirely — it would just be noise."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    _write_baseline_scene(root, "boring", "warn", worst={
        "metric": "morph_summary.pointcount_ratio_min",
        "baseline": 0.90, "current": 0.60,
        "delta": -0.30, "rel_delta": -0.33,
        "status": "warn", "direction": "lower_worse",
        "tol": 0.18, "reason": "|Δ|=0.30 > tol(0.18)",
        "tol_source": {"abs_tol": "default", "rel_tol": "default",
                       "regress_mult": "default"},
    })
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root))
    idx = (gallery / "index.html").read_text(encoding="utf-8")
    # tol value still shows because tol is not None, but no source annotation
    assert "abs=per_metric" not in idx
    assert "rel=scene" not in idx
    assert "abs=default" not in idx  # the whole "[abs=.../..]" chunk suppressed


# --------------------------------------------------------------------------
# Build25 — baseline history sparklines
# --------------------------------------------------------------------------


def _write_baseline_snapshot(path: Path, build: str, scenes: dict) -> None:
    """Emit a baseline JSON file at `path` (used both for archive and current)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"snapshot_build": build, "scenes": scenes}))


def _mk_history_scene(root: Path, name: str) -> None:
    """Minimal scene under outputs/<name> with orbit.mp4 + eval_report.
    Uses drift_mean so it lines up with SPARKLINE_METRICS."""
    d = root / "outputs" / name
    d.mkdir(parents=True)
    (d / "gaussians_scene.ply").write_bytes(b"PLY")
    (d / "orbit.mp4").write_bytes(b"MP4")
    (d / "eval_report.json").write_text(json.dumps({
        "grid": [3, 3],
        "morph_summary": {"num_morph_tiles": 5, "centroid_drift_mean": 0.028},
        "seam_signals": {"seam_delta_median": -4.6, "num_seam_points": 100},
    }))


def test_gallery_renders_sparkline_when_history_present(tmp_path, monkeypatch):
    """Two archived snapshots + a current baseline → sparkline chip on the
    card, complete with polyline points and title tooltip."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    _mk_history_scene(root, "3x3_images")

    # Build a small archive dir with two prior baselines + a current file.
    hdir = root / "configs" / "baseline_history"
    _write_baseline_snapshot(
        hdir / "Build21-20260601T090000.json", "Build21",
        {"3x3_images": {
            "morph_summary.centroid_drift_mean": 0.020,
            "seam_signals.seam_delta_median": -4.0,
        }},
    )
    _write_baseline_snapshot(
        hdir / "Build24-20260701T090000.json", "Build24",
        {"3x3_images": {
            "morph_summary.centroid_drift_mean": 0.024,
            "seam_signals.seam_delta_median": -4.5,
        }},
    )
    baseline_path = root / "configs" / "quality_baselines.json"
    _write_baseline_snapshot(baseline_path, "Build25",
                             {"3x3_images": {
                                 "morph_summary.centroid_drift_mean": 0.028,
                                 "seam_signals.seam_delta_median": -4.6,
                             }})

    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root),
                     history_dir=str(hdir), baseline_path=str(baseline_path))
    idx = (gallery / "index.html").read_text(encoding="utf-8")

    # Both sparkline chips rendered
    assert 'class="badge spark"' in idx
    assert idx.count('<svg class="spark-svg') >= 2
    # drift metric is higher_worse (red), seam metric is lower_worse (teal)
    assert "dir-higher_worse" in idx
    assert "dir-lower_worse" in idx
    # Polyline with ≥3 points (2 archive + 1 current per metric)
    assert "<polyline" in idx
    # Title tooltip carries every build tag we seeded
    assert "Build21" in idx and "Build24" in idx and "Build25" in idx
    # Current is marked with *
    assert "Build25 *" in idx
    # Labels
    assert "drift trend" in idx and "seam Δ trend" in idx

    # manifest carries raw sparkline rows for downstream
    parsed = json.loads((gallery / "manifest.json").read_text())
    scene = next(s for s in parsed["scenes"] if s["name"] == "3x3_images")
    sparks = scene.get("sparklines") or {}
    assert "morph_summary.centroid_drift_mean" in sparks
    drift_rows = sparks["morph_summary.centroid_drift_mean"]
    # 3 snapshots × drift value each
    assert [r["value"] for r in drift_rows] == [0.020, 0.024, 0.028]
    assert drift_rows[-1]["is_current"] is True


def test_gallery_omits_sparkline_when_single_point(tmp_path, monkeypatch):
    """Only the current baseline exists (no archives yet) — a single point
    doesn't tell a trend, so the chip must not render."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    _mk_history_scene(root, "3x3_images")

    hdir = root / "configs" / "baseline_history"   # empty / nonexistent
    baseline_path = root / "configs" / "quality_baselines.json"
    _write_baseline_snapshot(baseline_path, "Build25",
                             {"3x3_images": {
                                 "morph_summary.centroid_drift_mean": 0.028,
                                 "seam_signals.seam_delta_median": -4.6,
                             }})

    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root),
                     history_dir=str(hdir), baseline_path=str(baseline_path))
    idx = (gallery / "index.html").read_text(encoding="utf-8")
    # No sparkline chip usage in the actual card body
    assert 'class="badge spark"' not in idx
    # But CSS defs still in the style block, which is fine
    assert ".spark-svg" in idx  # css class defined


def test_gallery_no_history_disables_sparklines(tmp_path, monkeypatch):
    """history_dir=None and baseline_path=None (CLI --no-history) → no
    sparklines even if archives exist on disk."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    _mk_history_scene(root, "3x3_images")

    hdir = root / "configs" / "baseline_history"
    _write_baseline_snapshot(
        hdir / "Build21-20260601T090000.json", "Build21",
        {"3x3_images": {"morph_summary.centroid_drift_mean": 0.020}},
    )
    baseline_path = root / "configs" / "quality_baselines.json"
    _write_baseline_snapshot(baseline_path, "Build25",
                             {"3x3_images": {
                                 "morph_summary.centroid_drift_mean": 0.028,
                             }})

    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root),
                     history_dir=None, baseline_path=None)
    idx = (gallery / "index.html").read_text(encoding="utf-8")
    assert 'class="badge spark"' not in idx
    # manifest sparklines dict empty (default_factory=dict)
    parsed = json.loads((gallery / "manifest.json").read_text())
    scene = next(s for s in parsed["scenes"] if s["name"] == "3x3_images")
    assert scene.get("sparklines") == {}


def test_gallery_sparkline_css_defs_always_present(tmp_path, monkeypatch):
    """CSS rules for `.badge.spark` etc. live in the shared <style> block,
    so they're in every gallery regardless of whether any card uses them."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    _mk_history_scene(root, "solo")
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root),
                     history_dir=None, baseline_path=None)
    idx = (gallery / "index.html").read_text(encoding="utf-8")
    assert ".badge.spark" in idx
    assert "dir-higher_worse" in idx and "dir-lower_worse" in idx




# ---------------------------------------------------------------------------
# Build26: health banner
# ---------------------------------------------------------------------------


def _mk_scene_with_verdicts(root: Path, name: str,
                            gate: str = "pass",
                            baseline: str = "ok",
                            gate_worst_metric: str = None,
                            gate_worst_value: float = None) -> None:
    """Scene under outputs/<name> whose eval_report carries gate + baseline
    verdicts so summarize_manifest can bucket it."""
    d = root / "outputs" / name
    d.mkdir(parents=True)
    (d / "gaussians_scene.ply").write_bytes(b"PLY")
    (d / "orbit.mp4").write_bytes(b"MP4")
    verdict = {"status": gate, "n_pass": 1, "n_warn": 0, "n_fail": 0,
               "n_skip": 0, "checks": []}
    if gate_worst_metric:
        verdict["checks"] = [{
            "status": gate, "metric": gate_worst_metric,
            "value": gate_worst_value, "reason": "boom",
        }]
    (d / "eval_report.json").write_text(json.dumps({
        "grid": [3, 3],
        "morph_summary": {"num_morph_tiles": 1, "centroid_drift_mean": 0.03},
        "gate_verdict": verdict,
        "baseline_verdict": {"status": baseline, "n_ok": 1, "n_warn": 0,
                             "n_regress": 0, "n_improve": 0,
                             "n_missing": 0, "n_skip": 0},
    }))


def test_gallery_banner_counts_gate_and_baseline(tmp_path, monkeypatch):
    """Banner renders one pill per gate+baseline bucket with the aggregated
    counts, and lands in the HTML head area (before the .grid)."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (10, 1.0))
    root = tmp_path / "proj"
    _mk_scene_with_verdicts(root, "ok_scene", gate="pass", baseline="ok")
    _mk_scene_with_verdicts(root, "warn_scene", gate="warn", baseline="warn",
                            gate_worst_metric="morph_summary.centroid_drift_mean",
                            gate_worst_value=0.06)
    _mk_scene_with_verdicts(root, "regress_scene", gate="pass",
                            baseline="regress")

    gallery = root / "outputs" / "gallery"
    manifest = bg.build_gallery(str(root / "outputs"), str(gallery), str(root),
                                history_dir=None, baseline_path=None,
                                title="banner test")
    idx = (gallery / "index.html").read_text(encoding="utf-8")

    # Banner div is present
    assert 'id="health-banner"' in idx
    # Aggregate counts show up
    assert "✓ pass 2" in idx
    assert "⚠ warn 1" in idx
    assert "↑↑ regress 1" in idx
    # Worst offender name surfaces in the banner
    assert "warn_scene" in idx or "regress_scene" in idx
    # Banner sits before the card grid, not after
    assert idx.index('id="health-banner"') < idx.index('id="scene-grid"')

    # Manifest carries the same summary so downstream consumers don't
    # re-derive it.
    assert "summary" in manifest
    assert manifest["summary"]["gate"]["pass"] == 2
    assert manifest["summary"]["baseline"]["regress"] == 1


def test_gallery_banner_empty_when_no_scenes(tmp_path, monkeypatch):
    """No scenes → banner still renders (all 0s), never crashes with div-by-0
    or missing keys."""
    monkeypatch.setattr(bg, "_ply_stats", lambda p: (0, 0.0))
    root = tmp_path / "proj"
    (root / "outputs").mkdir(parents=True)
    gallery = root / "outputs" / "gallery"
    bg.build_gallery(str(root / "outputs"), str(gallery), str(root),
                     history_dir=None, baseline_path=None)
    idx = (gallery / "index.html").read_text(encoding="utf-8")
    # Banner uses 0s across the board when there's nothing to summarize
    assert 'id="health-banner"' in idx
    assert "0 scenes" in idx
