"""Scoring for all-window SS noise screening and board white heatmaps."""

from __future__ import annotations

import numpy as np

from core.anchorworld.world_multidiffusion import screen_crop_score
from scripts.eval_world import _mask_board_counts


def test_screen_score_passes_thin_occupied_crop():
    score, ok = screen_crop_score(
        0.05, 800, 120, max_thick=0.25, min_occ=400, min_cols=64
    )
    assert ok and score == 0.0


def test_screen_score_rejects_empty_and_thick():
    _, empty_ok = screen_crop_score(
        float("nan"), 0, 0, max_thick=0.25, min_occ=400, min_cols=64
    )
    thick_score, thick_ok = screen_crop_score(
        0.8, 2000, 400, max_thick=0.25, min_occ=400, min_cols=64
    )
    sparse_score, sparse_ok = screen_crop_score(
        0.0, 10, 4, max_thick=0.25, min_occ=400, min_cols=64
    )
    assert not empty_ok and not thick_ok and not sparse_ok
    assert thick_score > 0 and sparse_score > 0


def test_board_counts_flip_y():
    mask = np.zeros((10, 10), dtype=bool)
    # Image row 0 (high iy) has one white pixel → iy=1 on a 2×2 grid.
    mask[0, 0] = True
    # Image bottom row → iy=0.
    mask[9, 9] = True
    counts = _mask_board_counts(mask, grid=2)
    assert counts[1][0] == 1
    assert counts[0][1] == 1
    assert counts[0][0] == 0
