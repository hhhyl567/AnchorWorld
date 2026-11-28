"""Test for scripts.eval_tile_quality._seam_metric.

Uses a synthetic scene ply constructed by hand to confirm the seam-detection
math (which x/z planes count as seams, what the mask looks like).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement


def _load_eval_module():
    """scripts/ 不在 sys.path,用 importlib 加载。"""
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "eval_tile_quality", root / "scripts" / "eval_tile_quality.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_tile_quality"] = mod
    spec.loader.exec_module(mod)
    return mod


FIELDS = ["x", "y", "z",
          "f_dc_0", "f_dc_1", "f_dc_2",
          "opacity",
          "scale_0", "scale_1", "scale_2",
          "rot_0", "rot_1", "rot_2", "rot_3"]


def _write_scene_ply(path, points):
    n = len(points)
    data = np.zeros(n, dtype=[(f, "f4") for f in FIELDS])
    for i, (x, y, z, op) in enumerate(points):
        data["x"][i] = x
        data["y"][i] = y
        data["z"][i] = z
        data["opacity"][i] = op
    data["scale_0"] = -3.5; data["scale_1"] = -3.5; data["scale_2"] = -3.5
    data["rot_0"] = 1.0
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(path))


def test_seam_metric_detects_boundary_dampening(tmp_path):
    """3x3 grid, span=1: 内部 seams at x=±0.5, z=±0.5.

    Interior points (opacity=2) 在 (0,0,0) 中心 tile; seam points (opacity=-3)
    在 x=+0.5, z=+0.5 附近。
    """
    m = _load_eval_module()
    pts = []
    # 中心 tile 密集,opacity=2(interior)
    for x in np.linspace(-0.3, 0.3, 5):
        for z in np.linspace(-0.3, 0.3, 5):
            pts.append((x, 0.0, z, 2.0))
    # seam band,opacity=-3
    for x in [-0.5, 0.5]:
        for z in np.linspace(-0.4, 0.4, 5):
            pts.append((x, 0.0, z, -3.0))
    for z in [-0.5, 0.5]:
        for x in np.linspace(-0.4, 0.4, 5):
            pts.append((x, 0.0, z, -3.0))

    ply_path = tmp_path / "scene.ply"
    _write_scene_ply(ply_path, pts)
    sig = m._seam_metric(str(ply_path), (3, 3), tile_span=1.0, band_frac=0.10)
    assert sig["num_seam_points"] >= 15  # 4 planes × ~5 pts each
    assert sig["median_seam_opacity"] < sig["median_global_opacity"]
    assert sig["seam_delta_median"] < -1.0


def test_seam_metric_handles_inf_via_clip(tmp_path):
    """TRELLIS 有时输出 inf opacity;clip 让 median 不炸。"""
    m = _load_eval_module()
    pts = [(0.0, 0.0, 0.0, float("inf")),
           (0.5, 0.0, 0.0, -5.0),
           (0.1, 0.0, 0.1, 1.5)]
    ply_path = tmp_path / "scene.ply"
    _write_scene_ply(ply_path, pts)
    sig = m._seam_metric(str(ply_path), (2, 1), tile_span=1.0, band_frac=0.15)
    assert np.isfinite(sig["median_global_opacity"])
    assert np.isfinite(sig["mean_global_opacity"])
