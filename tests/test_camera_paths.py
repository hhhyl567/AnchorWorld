"""Geometry unit tests for scripts.camera_paths.

Everything here is CPU-safe. The heavy path (DGR + video encoder) lives in
scripts/render_orbit_video.py and is exercised on GPU by hand.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts import camera_paths as cp


def _center() -> np.ndarray:
    return np.array([1.0, 2.0, 3.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# orbit
# ---------------------------------------------------------------------------


def test_orbit_is_on_ring():
    center = _center()
    frames = cp.orbit(center, size=2.0, frames=8, radius_scale=1.5, elevation_deg=20.0)
    assert len(frames) == 8
    r = 2.0 * 1.5
    for f in frames:
        d = float(np.linalg.norm(f.eye - center))
        assert abs(d - r) < 1e-3
        # target == center; up == -y (Build16.1: TRELLIS 输出的场景 y 朝下,
        # 相机 up 也翻成 -y 才能真正俯视物体上表面)
        np.testing.assert_allclose(f.target, center, atol=1e-6)
        np.testing.assert_allclose(f.up, [0, -1, 0], atol=1e-6)


def test_orbit_direction_flips_y_component_of_second_frame():
    """CW vs CCW: second frame azimuth should have opposite sin sign."""
    c = np.zeros(3, dtype=np.float32)
    cw = cp.orbit(c, size=1.0, frames=8, direction="cw", radius_scale=1.0,
                  elevation_deg=0.0)
    ccw = cp.orbit(c, size=1.0, frames=8, direction="ccw", radius_scale=1.0,
                   elevation_deg=0.0)
    # frame 1: az = ±2π/8; z = sin(az)
    assert cw[1].eye[2] * ccw[1].eye[2] < 0
    # magnitude equal
    assert abs(abs(cw[1].eye[2]) - abs(ccw[1].eye[2])) < 1e-4


# ---------------------------------------------------------------------------
# dolly_in
# ---------------------------------------------------------------------------


def test_dolly_in_gets_closer():
    c = _center()
    frames = cp.dolly_in(c, size=2.0, frames=12,
                         start_scale=3.0, end_scale=1.2,
                         elevation_deg=0.0, azimuth_deg=0.0, swing_deg=0.0)
    d0 = float(np.linalg.norm(frames[0].eye - c))
    d_last = float(np.linalg.norm(frames[-1].eye - c))
    assert d0 > d_last
    assert abs(d0 - 3.0 * 2.0) < 1e-3
    assert abs(d_last - 1.2 * 2.0) < 1e-3


# ---------------------------------------------------------------------------
# dual_ring
# ---------------------------------------------------------------------------


def test_dual_ring_hits_both_elevations():
    c = _center()
    frames = cp.dual_ring(c, size=2.0, frames=48,
                          radius_scale=1.5, elev_low_deg=5.0, elev_high_deg=45.0)
    # Build16.1: y 朝下,elevation → eye 沿 -y 方向偏移。取 |Δy| 的极值。
    ys = np.array([abs(f.eye[1] - c[1]) for f in frames])
    r = 2.0 * 1.5
    y_low = r * math.sin(math.radians(5.0))
    y_high = r * math.sin(math.radians(45.0))
    assert ys.min() < y_low + 0.05
    assert ys.max() > y_high - 0.05


# ---------------------------------------------------------------------------
# arc
# ---------------------------------------------------------------------------


def test_arc_endpoints_hit_start_and_end_azimuth():
    c = np.zeros(3, dtype=np.float32)
    frames = cp.arc(c, size=1.0, frames=17, radius_scale=1.0,
                    start_az_deg=-60.0, end_az_deg=60.0, elevation_deg=0.0,
                    target_drift=0.0)
    # first frame azimuth
    az0 = math.atan2(frames[0].eye[2], frames[0].eye[0])
    az1 = math.atan2(frames[-1].eye[2], frames[-1].eye[0])
    assert abs(math.degrees(az0) - (-60.0)) < 1e-2
    assert abs(math.degrees(az1) - 60.0) < 1e-2


def test_arc_target_drift_raises_target_y():
    c = np.array([0, 5, 0], dtype=np.float32)
    frames = cp.arc(c, size=2.0, frames=8, target_drift=0.5)
    # Build16.1: -y = world "up",target 抬升沿 -y 方向。
    assert abs(frames[0].target[1] - c[1]) < 1e-3
    assert frames[-1].target[1] < c[1]


# ---------------------------------------------------------------------------
# spline
# ---------------------------------------------------------------------------


def test_spline_closed_loops_seamlessly():
    c = _center()
    # 256 frames → 1/256 of the loop between last and first; wide default control
    # points can still leave a gap, but it should shrink monotonically with density.
    coarse = cp.spline(c, size=2.0, frames=32, closed=True)
    dense = cp.spline(c, size=2.0, frames=256, closed=True)
    d_coarse = float(np.linalg.norm(coarse[0].eye - coarse[-1].eye))
    d_dense = float(np.linalg.norm(dense[0].eye - dense[-1].eye))
    assert d_dense < d_coarse
    assert d_dense < 0.5  # 256 frames should close within 0.5 world units


def test_spline_requires_2_control_points():
    c = _center()
    with pytest.raises(ValueError):
        cp.spline(c, size=1.0, frames=8, control_points=[(0.0, 0.0, 1.0)])


# ---------------------------------------------------------------------------
# registry / dispatch
# ---------------------------------------------------------------------------


def test_make_path_dispatches_to_orbit():
    c = _center()
    a = cp.make_path("orbit", c, 2.0, 4)
    b = cp.orbit(c, 2.0, 4)
    for fa, fb in zip(a, b):
        np.testing.assert_allclose(fa.eye, fb.eye)
        np.testing.assert_allclose(fa.target, fb.target)


def test_make_path_unknown_name_raises():
    with pytest.raises(ValueError, match="unknown camera path"):
        cp.make_path("does_not_exist", _center(), 1.0, 2)


def test_make_path_ignores_unused_kwargs():
    """Extra kwargs (e.g. --elevation-deg passed to arc) should be silently dropped."""
    c = _center()
    frames = cp.make_path("orbit", c, 2.0, 4, elevation_deg=30.0,
                          swing_deg=999.0, nonsense_arg="ignored")
    assert len(frames) == 4


# ---------------------------------------------------------------------------
# top_down + default-elevation regression (Build15 raised defaults)
# ---------------------------------------------------------------------------


def test_top_down_registered_and_high_elevation():
    """`top_down` must dispatch through make_path and produce a high-elevation ring."""
    c = np.zeros(3, dtype=np.float32)
    frames = cp.make_path("top_down", c, size=2.0, frames=12)
    # Build16.1: y 朝下,elevation → eye.y = -r * sin(70°) ≈ -2.632
    r = 2.0 * 1.4
    expected_y = -r * math.sin(math.radians(70.0))
    for f in frames:
        assert abs(f.eye[1] - expected_y) < 1e-3
        # radial distance in x-z plane ≈ r * cos(70°)
        r_xz = math.hypot(f.eye[0], f.eye[2])
        assert abs(r_xz - r * math.cos(math.radians(70.0))) < 1e-3


def test_default_orbit_elevation_is_now_top_down_leaning():
    """Regression: default orbit elevation raised to ≥ 45° so mp4 output isn't
    the ground-level "looking up" angle Build11–13 shipped with.
    Build16.1: 在 -y-up 约定下,"更高"意味着 eye.y 更负,所以断言 eye.y <= -r*sin(45°)。"""
    c = np.zeros(3, dtype=np.float32)
    frames = cp.orbit(c, size=2.0, frames=4)  # all defaults
    r = 2.0 * 1.8  # default radius_scale
    max_y = -r * math.sin(math.radians(45.0)) + 1e-3
    for f in frames:
        assert f.eye[1] <= max_y, (
            f"orbit default elevation regressed to a low angle: eye.y={f.eye[1]} > {max_y}"
        )
