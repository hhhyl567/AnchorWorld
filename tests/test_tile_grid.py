"""Tests for :mod:`core.tile_grid` and :mod:`core.weight_schedules`.

These validate the spatial weight computation that drives every non-anchor
tile's K-target morph. They're pure numeric — no torch or GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from core.tile_grid import compute_tile_weights, tile_layout
from core.weight_schedules import (
    bilinear_4corners,
    normalize_and_prune,
    softmax_rbf,
)


# --------------------------------------------------------------------------
# weight_schedules
# --------------------------------------------------------------------------

def test_bilinear_at_corners_is_one_hot():
    corners = [(0, 0), (2, 0), (0, 2), (2, 2)]  # TL, TR, BL, BR
    assert bilinear_4corners((0, 0), corners) == [1.0, 0.0, 0.0, 0.0]
    assert bilinear_4corners((2, 0), corners) == [0.0, 1.0, 0.0, 0.0]
    assert bilinear_4corners((0, 2), corners) == [0.0, 0.0, 1.0, 0.0]
    assert bilinear_4corners((2, 2), corners) == [0.0, 0.0, 0.0, 1.0]


def test_bilinear_center_is_quarter():
    corners = [(0, 0), (2, 0), (0, 2), (2, 2)]
    w = bilinear_4corners((1, 1), corners)
    assert w == [0.25, 0.25, 0.25, 0.25]


def test_bilinear_edge_mid_is_half_split():
    corners = [(0, 0), (2, 0), (0, 2), (2, 2)]
    # top edge midpoint → 0.5 TL + 0.5 TR
    assert bilinear_4corners((1, 0), corners) == [0.5, 0.5, 0.0, 0.0]
    # left edge midpoint → 0.5 TL + 0.5 BL
    assert bilinear_4corners((0, 1), corners) == [0.5, 0.0, 0.5, 0.0]


def test_bilinear_clamps_outside_rect():
    corners = [(0, 0), (2, 0), (0, 2), (2, 2)]
    # (-1, -1) → clamped to (0, 0) → 100% TL
    assert bilinear_4corners((-1, -1), corners) == [1.0, 0.0, 0.0, 0.0]


def test_bilinear_rejects_bad_input():
    with pytest.raises(ValueError):
        bilinear_4corners((0, 0), [(0, 0), (0, 0), (0, 0), (0, 0)])  # degenerate
    with pytest.raises(ValueError):
        bilinear_4corners((0, 0), [(0, 0), (1, 1), (2, 2)])  # 3 corners


def test_softmax_rbf_sums_to_one():
    w = softmax_rbf((1.0, 1.0), [(0, 0), (2, 0), (0, 2), (2, 2)], temperature=1.0)
    assert abs(sum(w) - 1.0) < 1e-9
    # Symmetric position → uniform weights
    assert all(abs(x - 0.25) < 1e-9 for x in w)


def test_softmax_rbf_prefers_close_anchor():
    w = softmax_rbf((0.1, 0.1), [(0, 0), (10, 10)], temperature=1.0)
    assert w[0] > w[1]  # nearer anchor wins
    assert abs(sum(w) - 1.0) < 1e-9


def test_softmax_rbf_bad_temperature():
    with pytest.raises(ValueError):
        softmax_rbf((0, 0), [(0, 0), (1, 1)], temperature=0.0)


def test_normalize_and_prune_drops_small_weights():
    idx, w = normalize_and_prune([0.9, 1e-4, 0.1], threshold=1e-3)
    assert idx == [0, 2]
    assert abs(w[0] - 0.9) < 1e-9
    assert abs(w[1] - 0.1) < 1e-9


def test_normalize_and_prune_all_zero_falls_back_to_argmax():
    idx, w = normalize_and_prune([1e-6, 5e-7, 1e-8], threshold=1e-3)
    assert idx == [0]  # largest of the too-small values
    assert w == [1.0]


# --------------------------------------------------------------------------
# tile_grid.compute_tile_weights
# --------------------------------------------------------------------------

def test_compute_tile_weights_3x3_four_corners_barycentric():
    anchors = {"nw": (0, 0), "ne": (2, 0), "sw": (0, 2), "se": (2, 2)}
    w = compute_tile_weights((3, 3), anchors, mode="barycentric")
    assert w.shape == (3, 3, 4)
    # Every tile sums to 1
    assert np.allclose(w.sum(axis=-1), 1.0)
    # Corners are one-hot on the correct anchor
    ids = list(anchors.keys())
    idx = {aid: i for i, aid in enumerate(ids)}
    assert w[0, 0, idx["nw"]] == 1.0
    assert w[0, 2, idx["ne"]] == 1.0
    assert w[2, 0, idx["sw"]] == 1.0
    assert w[2, 2, idx["se"]] == 1.0
    # Center is uniform quarter each
    assert np.allclose(w[1, 1], 0.25)
    # Edge midpoint
    assert np.allclose(w[0, 1], [0.5, 0.5, 0, 0])  # (x=1,y=0), row = w[y, x]


def test_compute_tile_weights_softmax_rbf_for_3_anchors():
    # 3 anchors → bilinear disabled, softmax_rbf used
    anchors = {"a": (0, 0), "b": (2, 0), "c": (1, 2)}
    w = compute_tile_weights((3, 3), anchors, mode="barycentric", temperature=1.0)
    assert w.shape == (3, 3, 3)
    assert np.allclose(w.sum(axis=-1), 1.0)
    # Anchor positions stay one-hot regardless of mode
    assert w[0, 0, 0] == 1.0
    assert w[0, 2, 1] == 1.0
    assert w[2, 1, 2] == 1.0


def test_compute_tile_weights_softmax_rbf_explicit():
    anchors = {"a": (0, 0), "b": (2, 2)}
    w = compute_tile_weights((3, 3), anchors, mode="softmax_rbf", temperature=1.0)
    assert w.shape == (3, 3, 2)
    assert np.allclose(w.sum(axis=-1), 1.0)


def test_tile_layout_orders_anchors_then_edge_then_center():
    anchors = {"nw": (0, 0), "ne": (2, 0), "sw": (0, 2), "se": (2, 2)}
    tiles = tile_layout((3, 3), anchors)
    assert len(tiles) == 9
    # First 4 must be anchors
    for t in tiles[:4]:
        assert t["is_anchor"]
    # Center is last
    assert tiles[-1]["x"] == 1 and tiles[-1]["y"] == 1
    # Every tile has weights matching anchor ids and summing to ~1
    for t in tiles:
        assert set(t["weights"].keys()) == set(anchors.keys())
        assert abs(sum(t["weights"].values()) - 1.0) < 1e-6


def test_tile_layout_marks_correct_anchor_id():
    anchors = {"nw": (0, 0), "ne": (2, 0), "sw": (0, 2), "se": (2, 2)}
    tiles = tile_layout((3, 3), anchors)
    hit = {t["anchor_id"] for t in tiles if t["is_anchor"]}
    assert hit == {"nw", "ne", "sw", "se"}
    # Non-anchor tiles have anchor_id = None
    assert all(t["anchor_id"] is None for t in tiles if not t["is_anchor"])
