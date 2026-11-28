"""Dry-run smoke test: build_world.main(dry_run=True) 走完全流程，产合成 PLY。

覆盖 build_world 内所有编排代码路径（config load / weights / layout / blend /
splat / debug logs），跳过 TRELLIS 采样。用于 CI 与无 GPU 演示。
"""

from __future__ import annotations

import json
from pathlib import Path

from pipeline import build_world

ROOT = Path(__file__).resolve().parent.parent


def _write_dry_config(tmp_path: Path) -> Path:
    """4-anchor 3×3，混合 image / prompt 类（dry-run 里都不真读）。"""
    cfg = {
        "name": "dry_run_3x3",
        "grid": {"w": 3, "h": 3},
        "anchors": [
            {"id": "nw", "position": [0, 0], "image": "nw.png", "label": "electronic"},
            {"id": "ne", "position": [2, 0], "prompt": "buildings", "label": "anime"},
            {"id": "sw", "position": [0, 2], "prompt": "buildings", "label": "remote-sensing"},
            {"id": "se", "position": [2, 2], "image": "se.png", "label": "medieval"},
        ],
        "morphing": {
            "sparse_structure_steps": 5,
            "slat_steps": 5,
            "cfg_strength": 3.5,
            "seed": 7,
            "single_cond_threshold": 0.85,
        },
        "blend": {"compute_rescaled": True},
        "viewer": {"port": 8000, "auto_open": False},
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    return cfg_path


def test_dry_run_3x3(tmp_path):
    cfg_path = _write_dry_config(tmp_path)
    out_dir = tmp_path / "out"

    scene_ply = build_world.main(
        config=str(cfg_path),
        out=str(out_dir),
        dry_run=True,
    )

    # 每 tile 一个 mesh.ply
    for y in range(3):
        for x in range(3):
            tile_ply = out_dir / f"{x},{y}" / "mesh.ply"
            info = out_dir / f"{x},{y}" / "tile_info.json"
            assert tile_ply.exists(), f"missing {tile_ply}"
            assert info.exists(), f"missing {info}"

    # scene.ply + .splat
    assert Path(scene_ply).exists()
    splat = Path(scene_ply).with_suffix(".splat")
    assert splat.exists()

    # debug 产物
    weights_json = out_dir / "debug" / "weights.json"
    per_tile_log = out_dir / "debug" / "per_tile_log.json"
    assert weights_json.exists()
    assert per_tile_log.exists()

    log_data = json.loads(per_tile_log.read_text())
    assert len(log_data) == 9
    # 4 个 anchor tile should have 1-active-anchor weight_active
    anchor_tiles = [d for d in log_data if len(d["weights_active"]) == 1]
    assert len(anchor_tiles) >= 4

    # weights.json 结构
    wjs = json.loads(weights_json.read_text())
    assert wjs["grid"] == [3, 3]
    assert len(wjs["tiles"]) == 9


def test_dry_run_2x2(tmp_path):
    """最小 2×2，4 anchor 全占角。所有 tile 都是 anchor。"""
    cfg = {
        "name": "dry_2x2",
        "grid": {"w": 2, "h": 2},
        "anchors": [
            {"id": "a", "position": [0, 0], "image": "a.png", "label": "electronic"},
            {"id": "b", "position": [1, 0], "image": "b.png", "label": "anime"},
            {"id": "c", "position": [0, 1], "image": "c.png", "label": "remote-sensing"},
            {"id": "d", "position": [1, 1], "image": "d.png", "label": "medieval"},
        ],
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    scene_ply = build_world.main(config=str(cfg_path), out=str(tmp_path / "out"), dry_run=True)
    assert Path(scene_ply).exists()


def test_dry_run_rejects_bad_config(tmp_path):
    """dry_run 也要走 config 校验。"""
    import pytest

    bad = {"grid": {"w": 3, "h": 3},
           "anchors": [{"id": "x", "position": [0, 0]}]}  # 缺 image/prompt
    cfg_path = tmp_path / "bad.json"
    cfg_path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        build_world.main(config=str(cfg_path), out=str(tmp_path / "out"), dry_run=True)
