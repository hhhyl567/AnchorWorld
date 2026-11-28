"""Test that ``SMW_SYNCITY_STUB=1`` degrades stitch_images/stitch_slats path
to the pure-geometry edge_fade concat, so configs that request the full
SynCity path can still be validated on machines without Blender / FLUX server.
"""

from __future__ import annotations

import numpy as np
from plyfile import PlyData, PlyElement

from pipeline import blend_wrapper


FIELDS = ["x", "y", "z",
          "f_dc_0", "f_dc_1", "f_dc_2",
          "opacity",
          "scale_0", "scale_1", "scale_2",
          "rot_0", "rot_1", "rot_2", "rot_3"]


def _tile(path, n=30, opacity=2.0, seed=0):
    data = np.zeros(n, dtype=[(f, "f4") for f in FIELDS])
    rng = np.random.default_rng(seed)
    data["x"] = rng.uniform(-0.5, 0.5, n).astype(np.float32)
    data["y"] = rng.uniform(-0.5, 0.5, n).astype(np.float32)
    data["z"] = rng.uniform(-0.5, 0.5, n).astype(np.float32)
    data["opacity"] = opacity
    data["scale_0"] = -3.5; data["scale_1"] = -3.5; data["scale_2"] = -3.5
    data["rot_0"] = 1.0
    PlyData([PlyElement.describe(data, "vertex")], text=False).write(str(path))


def test_syncity_stub_falls_back_without_blender(tmp_path, monkeypatch):
    monkeypatch.setenv("SMW_SYNCITY_STUB", "1")
    for y in range(2):
        for x in range(2):
            (tmp_path / f"{x},{y}").mkdir()
            _tile(tmp_path / f"{x},{y}" / "mesh.ply", n=40, seed=x * 10 + y)

    # stitch_images=True normally requires Blender + FLUX; stub falls back.
    out_ply = blend_wrapper.run(
        str(tmp_path), (2, 2),
        stitch_images=True,
        stitch_slats=False,
        tile_span=1.0,
    )
    assert out_ply.endswith("gaussians_scene.ply")
    v = PlyData.read(out_ply)["vertex"]
    # 2x2 tiles × 40 pts = 160
    assert len(v) == 160
    # syncity_stub 强制 edge_fade → 边界 opacity 应显著低于中心
    ops = np.asarray(v["opacity"])
    assert ops.min() < 0.5 or ops.mean() < 1.9, (
        f"expected edge_fade dampening under syncity stub, got ops min={ops.min()}, mean={ops.mean()}"
    )


def test_syncity_stub_writes_grid_info(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("SMW_SYNCITY_STUB", "1")
    for y in range(2):
        for x in range(2):
            (tmp_path / f"{x},{y}").mkdir()
            _tile(tmp_path / f"{x},{y}" / "mesh.ply", n=10)
    blend_wrapper.run(str(tmp_path), (2, 2), stitch_slats=True, tile_span=1.0)
    grid_info = json.loads((tmp_path / "grid_info.json").read_text())
    assert len(grid_info) == 4
