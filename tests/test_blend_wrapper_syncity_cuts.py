"""Tests for :mod:`pipeline.blend_wrapper` 的 Build28 syncity_cuts 路径。

- ``use_syncity_cuts=True`` 会写 ``cuts.json`` 并把裁剪应用到 concat 阶段
- cuts + edge_fade 可组合(先裁再羽化)
- 场景 .ply 点数 ≤ 未开 cuts 时的点数(裁剪单调不增)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from pipeline import blend_wrapper


def _make_tile(path: Path, n: int = 400, span: float = 0.4, seed: int = 0):
    """写一个"外圈冗余点 + 中心正常"的合成 tile,让 cuts 有机会裁掉外圈。"""
    from core.tile_cutting import SH_C0

    fields = ["x", "y", "z",
              "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity",
              "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros(n, dtype=[(f, "f4") for f in fields])
    rng = np.random.default_rng(seed)
    # 内圈 (0.7*n)
    n_inner = int(0.7 * n)
    data["x"][:n_inner] = rng.uniform(-0.2, 0.2, n_inner)
    data["y"][:n_inner] = rng.uniform(-0.2, 0.2, n_inner)
    data["z"][:n_inner] = rng.uniform(0.0, 0.2, n_inner)
    sh_inner = (np.array([0.4, 0.4, 0.4]) - 0.5) / SH_C0
    data["f_dc_0"][:n_inner] = sh_inner[0]
    data["f_dc_1"][:n_inner] = sh_inner[1]
    data["f_dc_2"][:n_inner] = sh_inner[2]
    # 外圈:高 z 变化,应触发 z_boundary
    data["x"][n_inner:] = rng.uniform(-span, span, n - n_inner)
    data["y"][n_inner:] = rng.uniform(-span, span, n - n_inner)
    data["z"][n_inner:] = rng.uniform(0.4, 0.6, n - n_inner)
    sh_outer = (np.array([0.9, 0.1, 0.1]) - 0.5) / SH_C0
    data["f_dc_0"][n_inner:] = sh_outer[0]
    data["f_dc_1"][n_inner:] = sh_outer[1]
    data["f_dc_2"][n_inner:] = sh_outer[2]
    data["rot_0"] = 1.0
    data["opacity"] = 2.0
    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=False).write(str(path))


def _grid(tmp_path: Path, W: int, H: int):
    for y in range(H):
        for x in range(W):
            d = tmp_path / f"{x},{y}"
            d.mkdir()
            _make_tile(d / "mesh.ply", seed=x * 100 + y)


def test_use_syncity_cuts_writes_cuts_json(tmp_path):
    _grid(tmp_path, 2, 2)
    out = blend_wrapper.run(str(tmp_path), (2, 2), use_syncity_cuts=True,
                             cuts_num_bins=48, tile_span=1.0)
    for y in range(2):
        for x in range(2):
            assert (tmp_path / f"{x},{y}" / "cuts.json").exists()
    idx = json.loads((tmp_path / "cuts_index.json").read_text())
    assert len(idx["tiles"]) == 4


def test_syncity_cuts_reduces_scene_point_count(tmp_path):
    """开 cuts 后场景点数应 ≤ 不开 cuts 的场景点数。"""
    _grid(tmp_path, 2, 2)
    out_naive = tmp_path / "gaussians_scene.ply"
    blend_wrapper.run(str(tmp_path), (2, 2), tile_span=1.0)
    n_naive = PlyData.read(str(out_naive))["vertex"].data.shape[0]

    # 再跑一次 cuts 版本
    (tmp_path / "gaussians_scene.ply").unlink()
    blend_wrapper.run(str(tmp_path), (2, 2), use_syncity_cuts=True,
                     cuts_num_bins=48, tile_span=1.0)
    n_cut = PlyData.read(str(out_naive))["vertex"].data.shape[0]
    assert n_cut <= n_naive, f"syncity_cuts 反而增加了点数: {n_naive} -> {n_cut}"


def test_syncity_cuts_combines_with_edge_fade(tmp_path):
    """cuts + edge_fade 组合:场景 opacity 里应有一部分被 fade 到较低值。"""
    _grid(tmp_path, 2, 2)
    blend_wrapper.run(str(tmp_path), (2, 2),
                       use_syncity_cuts=True, edge_fade=True,
                       fade_frac=0.15, fade_logit=3.0,
                       cuts_num_bins=32, tile_span=1.0)
    scene = PlyData.read(str(tmp_path / "gaussians_scene.ply"))["vertex"].data
    # 至少有一部分 opacity 低于原始 2.0 - 1.0(edge_fade 起效的证据)
    assert (scene["opacity"] < 1.0).any(), "edge_fade 没有作用到 cuts 后的场景"


def test_stub_syncity_stitch_still_applies_cuts(tmp_path, monkeypatch):
    """SMW_SYNCITY_STUB=1 走降级路径时,use_syncity_cuts 仍需生效。"""
    _grid(tmp_path, 2, 2)
    monkeypatch.setenv("SMW_SYNCITY_STUB", "1")
    blend_wrapper.run(str(tmp_path), (2, 2), stitch_images=True,
                       use_syncity_cuts=True, cuts_num_bins=48, tile_span=1.0)
    assert (tmp_path / "cuts_index.json").exists()


def test_default_path_no_cuts_written(tmp_path):
    """不开 use_syncity_cuts 时,不应产生 cuts.json,兼容老工作流。"""
    _grid(tmp_path, 2, 1)
    blend_wrapper.run(str(tmp_path), (2, 1), tile_span=1.0)
    assert not (tmp_path / "cuts_index.json").exists()
    assert not (tmp_path / "0,0" / "cuts.json").exists()
