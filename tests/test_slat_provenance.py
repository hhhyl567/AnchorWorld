"""SLAT provenance 条件单测：逐体素来源网格 + point_weights 构建。"""

from __future__ import annotations

import numpy as np
import pytest

from core.topo_compose import (
    compose_geometry_union,
    grown_column_grid,
    provenance_point_weights,
)


def _column(x, y, zs):
    zs = np.asarray(list(zs), dtype=np.int64)
    out = np.zeros((zs.shape[0], 4), dtype=np.int64)
    out[:, 1] = x
    out[:, 2] = y
    out[:, 3] = zs
    return out


# ── compose_geometry_union 的逐体素 provenance ───────────────────────────────


def test_union_prov_per_voxel_not_per_column():
    """逐体素（非逐柱）：供体够不到的环境基座底 = 环境(0)，供体放置段 = 概念(1)。"""
    env = np.concatenate(
        [_column(x, y, range(4, 10)) for x in range(16) for y in range(16)
         if (x, y) != (5, 5)]
        + [_column(5, 5, range(0, 10))],  # (5,5) 环境柱加深到 z=0（不带 slab 重复）
        axis=0,
    )
    da = np.concatenate(
        [_column(x, y, range(4, 10)) for x in range(16) for y in range(16)
         if (x, y) != (5, 5)]
        + [_column(5, 5, range(12, 18))],  # (5,5) 供体塔（不下挖：6 体素 p15=底）
        axis=0,
    )
    w_env = np.zeros(env.shape[0]); w_env[(env[:, 1] == 5) & (env[:, 2] == 5)] = 1.0
    wa = ((da[:, 1] == 5) & (da[:, 2] == 5)).astype(np.float64)
    out, dm, prov = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=(16, 16), ground_pct=15.0, smooth_k=1, fill=True,
        z_lo=0, z_hi=31, select="polarity", return_prov=True,
    )
    assert prov.shape == (16, 16, 32)
    # env 柱 (5,5)：g_env=1（p15），地壳 {0,1}；供体塔放到 z'=1..6。
    assert prov[5, 5, 0] == 0   # 供体够不到的环境基座底
    assert prov[5, 5, 4] == 1   # 供体放置段
    assert prov[5, 5, 6] == 1   # 供体塔顶
    assert prov[5, 5, 7] == 0   # 塔顶之上无体素
    assert prov[7, 7].sum() == 0  # 纯环境柱全 0
    # prov=1 的体素都在输出里
    sel = out[(out[:, 1] == 5) & (out[:, 2] == 5)]
    assert (prov[5, 5, sel[:, 3]] == 1).sum() > 0


def test_union_prov_marks_bridged_as_concept():
    env = np.concatenate(
        [_column(x, y, range(4, 10)) for x in range(16) for y in range(16)],
        axis=0,
    )
    da = np.concatenate(
        [_column(x, y, range(4, 10)) for x in range(16) for y in range(16)
         if not (x == 5 and y == 5)]
        + [_column(5, y, range(10, 16)) for y in range(16) if y != 5],
        axis=0,
    )
    w_env = np.zeros(env.shape[0]); w_env[env[:, 1] == 5] = 1.0
    wa = (da[:, 1] == 5).astype(np.float64)
    out, dm, prov = compose_geometry_union(
        env, [da], w_env, [wa],
        grid_shape=(16, 16), ground_pct=15.0, smooth_k=1, fill=True,
        z_lo=0, z_hi=31, select="polarity", bridge_max_span=4, return_prov=True,
    )
    assert dm[5, 5] == -2            # 桥接柱
    assert prov[5, 5].sum() > 0      # 桥接体素 = 概念
    assert prov[5, 5, 4] == 1        # 桥接从地面填起，整柱概念


# ── provenance_point_weights ─────────────────────────────────────────────────


def test_point_weights_basic():
    prov = np.full((4, 4, 4), -1, dtype=np.int8)
    prov[1, 1, 2] = 0   # 类 0 概念体素
    prov[2, 2, 2] = 1   # 类 1
    coords = np.array(
        [[0, 1, 1, 2], [0, 2, 2, 2], [0, 0, 0, 0]], dtype=np.int64
    )
    pw = provenance_point_weights(prov, coords, 2)
    assert pw.shape == (3, 2)
    assert pw[0].tolist() == [1.0, 0.0]
    assert pw[1].tolist() == [0.0, 1.0]
    assert pw[2].tolist() == [0.0, 0.0]  # 环境体素


def test_point_weights_dilate_shell():
    prov = np.full((9, 9, 9), -1, dtype=np.int8)
    prov[4, 4, 4] = 0
    coords = np.array([[0, 4, 4, 4], [0, 5, 4, 4], [0, 6, 4, 4]], dtype=np.int64)
    pw = provenance_point_weights(prov, coords, 1, dilate=1, dilate_weight=0.5)
    assert pw[0, 0] == 1.0       # 核心
    assert pw[1, 0] == 0.5       # 壳层（1 体素内）
    assert pw[2, 0] == 0.0       # 壳层外
    # 壳层只扩进环境体素：两个概念核心相邻时互不稀释
    prov2 = np.full((9, 9, 9), -1, dtype=np.int8)
    prov2[4, 4, 4] = 0
    prov2[5, 4, 4] = 0
    pw2 = provenance_point_weights(prov2, coords, 1, dilate=1, dilate_weight=0.5)
    assert pw2[1, 0] == 1.0  # 仍是核心，不被邻核壳层覆盖


def test_point_weights_validation():
    prov = np.full((4, 4, 4), -1, dtype=np.int8)
    coords = np.zeros((2, 4), dtype=np.int64)
    with pytest.raises(ValueError):
        provenance_point_weights(prov, coords, 0)
    with pytest.raises(ValueError):
        provenance_point_weights(prov, coords, 1, dilate_weight=1.5)
    with pytest.raises(ValueError):
        provenance_point_weights(prov[0], coords, 1)


def test_shell_volume_ring_and_env_only():
    """provenance_shell_volume：壳层 = 指定类核心的 dilate 圈 ∩ 环境体素。"""
    from core.topo_compose import provenance_shell_volume

    prov = np.full((9, 9, 9), -1, dtype=np.int8)
    prov[4, 4, 4] = 0   # 类 0 核心
    prov[4, 4, 6] = 1   # 类 1 核心（两体素远）
    sv = provenance_shell_volume(prov, [0], 1)
    assert not sv[4, 4, 4]          # 核心本身不是壳层
    assert sv[5, 4, 4]              # 1 圈邻接 = 壳层
    assert sv[4, 4, 5]              # 类 0 朝类 1 方向的邻体素
    assert not sv[4, 4, 6]          # 类 1 核心不进壳层（只扩进环境体素）
    assert not sv[7, 7, 7]          # 远处不受影响
    sv2 = provenance_shell_volume(prov, [0], 2)
    assert sv2[4, 4, 5] and not sv2[4, 4, 6]
    # 未选中的类不出壳层
    sv3 = provenance_shell_volume(prov, [1], 1)
    assert sv3[4, 4, 5] and not sv3[4, 4, 4] and not sv3[5, 4, 4]


def test_shell_env_zero_wg():
    """壳层概念权重清零；核心不动；无壳层（None/全 False）逐位不变。"""
    import torch

    from core.anchorworld.world_multidiffusion import _shell_env_zero_wg

    wg = torch.tensor([1.0, 0.5, 0.0, 1.0])
    shell = torch.tensor([False, True, False, False])
    out = _shell_env_zero_wg(wg, shell)
    assert out.tolist() == [1.0, 0.0, 0.0, 1.0]
    # 无壳层 → 恒等（assemble/旧外观通道无此键，行为不变）
    assert _shell_env_zero_wg(wg, None) is wg
    assert torch.equal(_shell_env_zero_wg(wg, torch.zeros(4, dtype=torch.bool)), wg)
