"""CPU-safe smoke for scripts.render_orbit_video.

The heavy path (`render_orbit` / `batch`) requires CUDA + diff-gaussian-
rasterization and is exercised by hand on a GPU box. Here we only check:

1. The module imports cleanly (no top-level side-effects that require CUDA).
2. `_orbit_eye` produces the expected circular ring (radius, elevation).
3. `render_orbit` fails fast with a clear error when CUDA is unavailable,
   so the CLI never silently hangs on a CPU-only box.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

# `render_orbit_video` sits under `scripts/`, imported here directly.
from scripts import render_orbit_video as rov


def test_orbit_eye_is_on_ring_around_center():
    center = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    radius = 4.0
    elev = math.radians(20.0)

    # 8 azimuths span a full revolution; all points should sit at the same
    # euclidean distance from `center` and at the same y (elevation-dependent).
    ys, xz_r = [], []
    for i in range(8):
        az = 2.0 * math.pi * i / 8
        eye = rov._orbit_eye(center, radius, az, elev)
        d = float(np.linalg.norm(eye - center))
        assert abs(d - radius) < 1e-4, f"eye off ring: |eye-c|={d} vs r={radius}"
        ys.append(float(eye[1]))
        xz_r.append(float(np.hypot(eye[0] - center[0], eye[2] - center[2])))

    expected_y = center[1] + radius * math.sin(elev)
    expected_r_xz = radius * math.cos(elev)
    assert all(abs(y - expected_y) < 1e-4 for y in ys)
    assert all(abs(r - expected_r_xz) < 1e-4 for r in xz_r)


def test_render_orbit_refuses_without_cuda(tmp_path, monkeypatch):
    """No CUDA → clear RuntimeError, not a cryptic DGR import failure."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        rov.render_orbit(
            ply_path="does_not_matter.ply",
            out_path=str(tmp_path / "orbit.mp4"),
            frames=2, res=16, fps=1,
        )


def test_batch_empty_dir_returns_empty(tmp_path):
    """Batch on an empty dir should just log and return []."""
    out = rov.batch(str(tmp_path), pattern="gaussians_scene.ply")
    assert out == []
