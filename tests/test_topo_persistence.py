"""topo_persistence（方向 C：持续同调连续度量）单测。"""

from __future__ import annotations

import numpy as np

from core.topo_persistence import (
    component_gap_distances,
    occupancy_components,
    surface_h0_barcode,
)


def test_barcode_flat_band_single_component_zero_merges():
    """平曲面：所有合并高度 = 0，终态 1 个分量。"""
    S = np.full((10, 10), 5.0)
    band = np.zeros((10, 10), dtype=bool)
    band[4, 2:8] = True
    bc = surface_h0_barcode(S, band)
    assert bc["n_components"] == 1
    assert bc["summary"]["max"] == 0.0
    assert len(bc["merges"]) == 5  # 6 柱 → 5 次合并


def test_barcode_step_height_is_gap_scale():
    """带中段一处台阶 Δ=3：最大合并高度 = 3，断口位置 = 台阶两侧。"""
    S = np.full((10, 10), 5.0)
    S[:, 5:] = 8.0  # y=4|5 之间台阶
    band = np.zeros((10, 10), dtype=bool)
    band[4, 2:8] = True
    bc = surface_h0_barcode(S, band)
    assert bc["n_components"] == 1
    assert abs(bc["summary"]["max"] - 3.0) < 1e-9
    top = bc["merges"][0]
    assert {top[1], top[2]} == {(4, 4), (4, 5)}


def test_barcode_disconnected_band_components():
    """带本身两段（无邻接）：终态 2 个分量，合并数 = 总柱数 − 2。"""
    S = np.full((10, 10), 5.0)
    band = np.zeros((10, 10), dtype=bool)
    band[4, 1:3] = True
    band[4, 6:9] = True
    bc = surface_h0_barcode(S, band)
    assert bc["n_components"] == 2
    assert len(bc["merges"]) == 5 - 2


def test_barcode_junction_topology():
    """Y 形交叉口：三臂汇合，终态 1 分量，合并数 = 柱数 − 1（无环）。"""
    S = np.full((15, 15), 4.0)
    band = np.zeros((15, 15), dtype=bool)
    band[7, 2:13] = True       # 横臂
    band[2:7, 7] = True        # 上臂
    band[8:13, 7] = True       # 下臂
    bc = surface_h0_barcode(S, band)
    n_cols = int(band.sum())
    assert bc["n_components"] == 1
    assert len(bc["merges"]) == n_cols - 1


def _vox(cols):
    """[(x,y,z), ...] → [N,4] 整数体素。"""
    a = np.asarray(cols, dtype=np.int64)
    out = np.zeros((a.shape[0], 4), dtype=np.int64)
    out[:, 1:] = a
    return out


def test_occupancy_components_counts_and_sizes():
    """两段分离实心柱：2 个分量，大小正确；6 连通（面贴面才算）。"""
    seg_a = [(5, 5, z) for z in range(0, 4)]
    seg_b = [(5, 8, z) for z in range(0, 2)]   # y 方向隔开
    oc = occupancy_components(_vox(seg_a + seg_b))
    assert oc["n_components"] == 2
    assert oc["sizes_desc"].tolist() == [4, 2]


def test_occupancy_components_diagonal_not_connected():
    """角对角（非 6 连通）不算同一分量。"""
    oc = occupancy_components(_vox([(0, 0, 0), (1, 1, 0), (1, 0, 1)]))
    assert oc["n_components"] == 3
    # 面贴面连通
    oc2 = occupancy_components(_vox([(0, 0, 0), (1, 0, 0)]))
    assert oc2["n_components"] == 1


def test_occupancy_components_empty():
    oc = occupancy_components(np.zeros((0, 4), dtype=np.int64))
    assert oc["n_components"] == 0


def test_gap_distances_measures_break_scale():
    """两段间距 3 体素：最小分量间距 = 3（欧氏）。"""
    seg_a = [(5, 5, z) for z in range(4)]
    seg_b = [(5, 8, z) for z in range(4)]
    coords = _vox(seg_a + seg_b)
    oc = occupancy_components(coords)
    gaps = component_gap_distances(coords, oc["comp_id"], oc["sizes"], min_size=2)
    assert len(gaps) == 1
    assert abs(gaps[0][0] - 3.0) < 1e-9


def test_gap_distances_min_size_filter():
    """小碎块（< min_size）不参与断点配对。"""
    seg_a = [(5, 5, z) for z in range(4)]
    dust = [(0, 0, 0)]
    coords = _vox(seg_a + dust)
    oc = occupancy_components(coords)
    gaps = component_gap_distances(coords, oc["comp_id"], oc["sizes"], min_size=4)
    assert gaps == []  # 只剩 1 个大分量，无配对
