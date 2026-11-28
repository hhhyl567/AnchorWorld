"""Tests for :mod:`pipeline.per_tile_morph` — the anchor-vs-morph dispatch.

We validate the two decisions this module makes:

1. If the tile is an anchor AND a ``solo.ply`` exists in its cache, reuse it
   (no forward pass).
2. Otherwise, dispatch to :func:`run_k_target_morphing` with pruned active
   anchors and normalized weights. If ``max(weights) > single_cond_threshold``,
   collapse to a single-cond run.

We stub ``run_k_target_morphing`` so tests run CPU-only.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from pipeline import per_tile_morph


class _RecordingMorph:
    """Captures every call to run_k_target_morphing for later assertions."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, pipeline, anchor_caches, anchor_ids, weights,
                 morphing_params, seed, save_path, name, formats=("gaussian",),
                 bg_color=(1.0, 1.0, 1.0)):
        self.calls.append({
            "anchor_ids": list(anchor_ids),
            "weights": list(weights),
            "seed": seed,
            "save_path": save_path,
            "name": name,
        })
        # Emulate the write to <save_path>/mesh.ply
        Path(save_path).mkdir(parents=True, exist_ok=True)
        (Path(save_path) / "mesh.ply").write_bytes(b"")
        return {"gaussian": None, "slat": None, "coords": None,
                "save_path": save_path, "name": name}


@pytest.fixture
def recording_morph(monkeypatch):
    rec = _RecordingMorph()
    monkeypatch.setattr(per_tile_morph, "run_k_target_morphing", rec)
    return rec


def _make_caches(tmp_path, anchor_ids=("nw", "ne", "sw", "se"), with_solo=()):
    caches = {}
    for aid in anchor_ids:
        d = tmp_path / "cache" / aid
        d.mkdir(parents=True)
        if aid in with_solo:
            (d / "solo.ply").write_bytes(b"solo-ply-bytes")
        caches[aid] = {"cache_dir": str(d), "meta": {"id": aid, "label": aid}}
    return caches


def test_anchor_tile_with_solo_reuses_and_skips_morph(tmp_path, recording_morph):
    caches = _make_caches(tmp_path, with_solo=("nw",))
    tile = {"x": 0, "y": 0, "is_anchor": True, "anchor_id": "nw",
            "weights": {"nw": 1.0, "ne": 0.0, "sw": 0.0, "se": 0.0}}
    result = per_tile_morph.morph_one_tile(
        pipeline=None, tile_info=tile, anchor_caches=caches,
        morphing_params={}, out_dir=str(tmp_path), seed=42,
    )
    assert result["reused_solo"] is True
    # Morph function was NOT called
    assert recording_morph.calls == []
    # mesh.ply was copied from solo.ply
    dst = tmp_path / "0,0" / "mesh.ply"
    assert dst.exists() and dst.read_bytes() == b"solo-ply-bytes"


def test_single_cond_threshold_collapses_to_one_anchor(tmp_path, recording_morph):
    caches = _make_caches(tmp_path)
    tile = {"x": 1, "y": 0, "is_anchor": False, "anchor_id": None,
            "weights": {"nw": 0.9, "ne": 0.1, "sw": 0.0, "se": 0.0}}
    result = per_tile_morph.morph_one_tile(
        pipeline=None, tile_info=tile, anchor_caches=caches,
        morphing_params={}, out_dir=str(tmp_path), seed=42,
        single_cond_threshold=0.85,
    )
    assert result["reused_solo"] is False
    assert len(recording_morph.calls) == 1
    call = recording_morph.calls[0]
    # 0.9 > 0.85 → collapse to single anchor (nw)
    assert call["anchor_ids"] == ["nw"]
    assert call["weights"] == [1.0]


def test_k_cond_path_prunes_and_normalizes(tmp_path, recording_morph):
    caches = _make_caches(tmp_path)
    tile = {"x": 1, "y": 1, "is_anchor": False, "anchor_id": None,
            "weights": {"nw": 0.4, "ne": 0.3, "sw": 0.0005, "se": 0.2995}}
    per_tile_morph.morph_one_tile(
        pipeline=None, tile_info=tile, anchor_caches=caches,
        morphing_params={}, out_dir=str(tmp_path), seed=42,
        single_cond_threshold=0.85,
    )
    assert len(recording_morph.calls) == 1
    call = recording_morph.calls[0]
    # sw pruned (< 1e-3), rest renormalized
    assert set(call["anchor_ids"]) == {"nw", "ne", "se"}
    assert abs(sum(call["weights"]) - 1.0) < 1e-6
    # Weights preserve relative order (order should follow anchor_ids_all order)
    assert call["anchor_ids"] == ["nw", "ne", "se"]  # sw dropped, order preserved


def test_seed_offset_by_tile_position(tmp_path, recording_morph):
    caches = _make_caches(tmp_path)
    tile = {"x": 2, "y": 1, "is_anchor": False, "anchor_id": None,
            "weights": {"nw": 0.5, "ne": 0.5, "sw": 0.0, "se": 0.0}}
    per_tile_morph.morph_one_tile(
        pipeline=None, tile_info=tile, anchor_caches=caches,
        morphing_params={}, out_dir=str(tmp_path), seed=42,
    )
    # seed = 42 + 2*100 + 1 = 243
    assert recording_morph.calls[0]["seed"] == 243


def test_tile_info_json_is_written(tmp_path, recording_morph):
    caches = _make_caches(tmp_path)
    tile = {"x": 0, "y": 1, "is_anchor": False, "anchor_id": None,
            "weights": {"nw": 0.5, "ne": 0.0, "sw": 0.5, "se": 0.0}}
    per_tile_morph.morph_one_tile(
        pipeline=None, tile_info=tile, anchor_caches=caches,
        morphing_params={}, out_dir=str(tmp_path), seed=1,
    )
    info = json.loads((tmp_path / "0,1" / "tile_info.json").read_text())
    assert info["position"] == [0, 1]
    assert info["is_anchor"] is False
    assert info["anchor_id"] is None
    assert info["weights"]["nw"] == 0.5
