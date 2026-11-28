"""Tests for :mod:`pipeline.tile_boundary` (Build28) —— 用 dry-run 合成 tile
跑 boundary 抽取,验证:

- cuts.json 每 tile 都写盘,内容 schema 稳定
- cuts_index.json 里的 tile 数 = W*H
- apply_inplace=True 会备份原 mesh.ply 到 mesh.uncut.ply,而 mesh.ply 被
  裁剪(点数不多于原)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from pipeline import tile_boundary


def _write_synthetic_tile(path: Path, n_ground: int = 300, n_top: int = 50,
                          span: float = 0.4):
    """写一个含"地面 + 中心 bump"的合成 tile."""
    from core.tile_cutting import SH_C0

    fields = ["x", "y", "z",
              "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity",
              "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    n = n_ground + n_top
    data = np.zeros(n, dtype=[(f, "f4") for f in fields])
    rng = np.random.default_rng(int(hash(str(path)) & 0xFFFF))
    data["x"][:n_ground] = rng.uniform(-span, span, n_ground)
    data["y"][:n_ground] = rng.uniform(-span, span, n_ground)
    data["z"][:n_ground] = rng.uniform(0.0, 0.02, n_ground)

    sh_ground = (np.array([0.5, 0.5, 0.5]) - 0.5) / SH_C0
    data["f_dc_0"][:n_ground] = sh_ground[0]
    data["f_dc_1"][:n_ground] = sh_ground[1]
    data["f_dc_2"][:n_ground] = sh_ground[2]

    data["x"][n_ground:] = rng.uniform(-0.1, 0.1, n_top)
    data["y"][n_ground:] = rng.uniform(-0.1, 0.1, n_top)
    data["z"][n_ground:] = rng.uniform(0.2, 0.35, n_top)
    sh_top = (np.array([0.9, 0.2, 0.2]) - 0.5) / SH_C0
    data["f_dc_0"][n_ground:] = sh_top[0]
    data["f_dc_1"][n_ground:] = sh_top[1]
    data["f_dc_2"][n_ground:] = sh_top[2]

    data["rot_0"] = 1.0
    data["opacity"] = 2.0
    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False).write(str(path))


def _make_grid(tmp_path: Path, W: int, H: int):
    for y in range(H):
        for x in range(W):
            d = tmp_path / f"{x},{y}"
            d.mkdir()
            _write_synthetic_tile(d / "mesh.ply")
    return W, H


def test_run_writes_cuts_json_per_tile(tmp_path):
    W, H = _make_grid(tmp_path, 2, 2)
    r = tile_boundary.run(str(tmp_path), (W, H), num_bins=32)
    for y in range(H):
        for x in range(W):
            cpath = tmp_path / f"{x},{y}" / "cuts.json"
            assert cpath.exists(), f"({x},{y}) missing cuts.json"
            c = json.loads(cpath.read_text())
            assert set(c.keys()) == {"rgb_cut", "z_preserving_cut", "avg_z"}
            for kk in ("min_x", "max_x", "min_y", "max_y"):
                assert kk in c["rgb_cut"]
                assert kk in c["z_preserving_cut"]

    idx = json.loads((tmp_path / "cuts_index.json").read_text())
    assert idx["grid"] == [W, H]
    assert len(idx["tiles"]) == W * H
    assert r["tiles"][0]["cuts"]["rgb_cut"]["min_x"] < r["tiles"][0]["cuts"]["rgb_cut"]["max_x"]


def test_run_apply_inplace_backs_up_and_reduces_points(tmp_path):
    W, H = _make_grid(tmp_path, 2, 1)
    tile_boundary.run(str(tmp_path), (W, H), num_bins=64, apply_inplace=True)
    for x in range(W):
        d = tmp_path / f"{x},0"
        assert (d / "mesh.uncut.ply").exists(), "备份 mesh.uncut.ply 未生成"
        assert (d / "mesh.ply").exists()
        cut = PlyData.read(str(d / "mesh.ply"))["vertex"].data
        orig = PlyData.read(str(d / "mesh.uncut.ply"))["vertex"].data
        assert cut.shape[0] <= orig.shape[0]


def test_run_missing_tile_raises(tmp_path):
    (tmp_path / "0,0").mkdir()
    _write_synthetic_tile(tmp_path / "0,0" / "mesh.ply")
    # (1,0) 缺
    with pytest.raises(FileNotFoundError):
        tile_boundary.run(str(tmp_path), (2, 1), num_bins=16)


def test_detect_grid_shape(tmp_path):
    _make_grid(tmp_path, 3, 2)
    assert tile_boundary._detect_grid_shape(str(tmp_path)) == (3, 2)


def test_detect_grid_shape_empty_raises(tmp_path):
    with pytest.raises(RuntimeError):
        tile_boundary._detect_grid_shape(str(tmp_path))
