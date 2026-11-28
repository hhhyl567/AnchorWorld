"""render_tile_previews.resolve_world_y_up 的朝向自动判定测试。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import render_tile_previews as rtp  # noqa: E402


def test_explicit_arg_wins(tmp_path):
    ply = tmp_path / "gaussians_scene.ply"
    ply.write_bytes(b"ply")
    (tmp_path / "gaussians_scene_meta.json").write_text(json.dumps({"flip_y": True}))
    assert rtp.resolve_world_y_up(str(ply), False) is False
    assert rtp.resolve_world_y_up(str(ply), True) is True


def test_auto_from_meta_flip_y(tmp_path):
    ply = tmp_path / "gaussians_scene.ply"
    ply.write_bytes(b"ply")
    (tmp_path / "gaussians_scene_meta.json").write_text(json.dumps({"flip_y": True}))
    assert rtp.resolve_world_y_up(str(ply)) is True


def test_auto_ringfix_falls_back_to_scene_meta(tmp_path):
    # ringfix 派生 PLY 没有自己的 meta，应读同目录 gaussians_scene_meta.json
    ply = tmp_path / "gaussians_scene_ringfix.ply"
    ply.write_bytes(b"ply")
    (tmp_path / "gaussians_scene_meta.json").write_text(json.dumps({"flip_y": True}))
    assert rtp.resolve_world_y_up(str(ply)) is True


def test_auto_no_meta_defaults_false(tmp_path):
    ply = tmp_path / "solo_output.ply"
    ply.write_bytes(b"ply")
    assert rtp.resolve_world_y_up(str(ply)) is False
