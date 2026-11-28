"""Tests for :mod:`pipeline.blend_wrapper` — the MVP tile concat path.

Focus on the MVP (`stitch_images=False, stitch_slats=False`) branch, since the
SynCity path needs Blender + FLUX server which are impractical to spin up
in unit tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from pipeline import blend_wrapper


def _write_tile_ply(path: Path, n: int, xyz_offset=(0, 0, 0)):
    """Create a minimal Gaussian PLY at `path` with a controllable xyz base."""
    fields = ["x", "y", "z",
              "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity",
              "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros(n, dtype=[(f, "f4") for f in fields])
    rng = np.random.default_rng(0)
    data["x"] = rng.uniform(-0.1, 0.1, n) + xyz_offset[0]
    data["y"] = rng.uniform(-0.1, 0.1, n) + xyz_offset[1]
    data["z"] = rng.uniform(-0.1, 0.1, n) + xyz_offset[2]
    data["rot_0"] = 1.0
    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False).write(str(path))


def test_blend_concat_3x3_produces_correct_translation(tmp_path):
    W, H = 3, 3
    n_per = 20
    for y in range(H):
        for x in range(W):
            tile = tmp_path / f"{x},{y}"
            tile.mkdir()
            _write_tile_ply(tile / "mesh.ply", n_per, xyz_offset=(0, 0, 0))

    out_ply = blend_wrapper.run(str(tmp_path), (W, H),
                                stitch_images=False, stitch_slats=False,
                                tile_span=2.0)

    merged = PlyData.read(out_ply)
    v = merged["vertex"]
    assert len(v) == W * H * n_per

    # Center tile (1,1) has tx=tz=0 → xyz remain in [-0.1, 0.1]
    # Corner (0,0) has tx=-2, tz=-2 → xyz in [-2.1, -1.9]
    # Check that the min x is near -2.1 and max x near +2.1
    assert v["x"].min() < -1.9 and v["x"].min() > -2.2
    assert v["x"].max() > 1.9 and v["x"].max() < 2.2
    assert v["z"].min() < -1.9 and v["z"].max() > 1.9
    # y should be untouched
    assert v["y"].min() > -0.15 and v["y"].max() < 0.15


def test_blend_writes_grid_info_json(tmp_path):
    W, H = 2, 2
    for y in range(H):
        for x in range(W):
            tile = tmp_path / f"{x},{y}"
            tile.mkdir()
            _write_tile_ply(tile / "mesh.ply", n=5)
    blend_wrapper.run(str(tmp_path), (W, H), tile_span=1.0)
    grid_info = json.loads((tmp_path / "grid_info.json").read_text())
    assert len(grid_info) == 4
    keys = {(g["x"], g["y"]) for g in grid_info}
    assert keys == {(0, 0), (1, 0), (0, 1), (1, 1)}


def test_blend_missing_tile_raises(tmp_path):
    (tmp_path / "0,0").mkdir()
    _write_tile_ply(tmp_path / "0,0" / "mesh.ply", n=3)
    # Tile (1,0) is missing on purpose.
    with pytest.raises(FileNotFoundError):
        blend_wrapper.run(str(tmp_path), (2, 1))


def test_blend_single_tile_returns_translated_ply(tmp_path):
    (tmp_path / "0,0").mkdir()
    _write_tile_ply(tmp_path / "0,0" / "mesh.ply", n=10, xyz_offset=(0, 0, 0))
    out_ply = blend_wrapper.run(str(tmp_path), (1, 1), tile_span=1.0)
    # cx=cy=0, so no translation → xyz same as input
    v = PlyData.read(out_ply)["vertex"]
    assert v["x"].max() < 0.2 and v["x"].min() > -0.2
