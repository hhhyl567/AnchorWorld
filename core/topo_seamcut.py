"""seam_cut：带肩逐柱归属的二元图割复合（方向 A，Kwatra graph-cut 的体素柱版）。

现状问题：肩带的 ``(1−w)`` 渐缩切割是**内容无关的固定几何**——切割线
``cut − surf = (1−w)(top−g)`` 在高柱（树/建筑）处暴露 10+ 体素「从未当过
表面」的地壳，解码器对这类体素弱发射（小且透明、渲染为背景白）——白环/
残桩的总根源。bank_h/slope_cut 都是对这条固定曲线的手工补丁。

本模块把「哪些柱按概念处理（切到概念面+放置）、哪些柱保持环境」写成
**submodular 二元能量**，max-flow 求全局最优标注：

- 数据项（体素单位）：
  - ``D(1) = ε + max(0, bed − g) + max(0, env_surf − surf)``：概念处理的本
    征代价 = 水柱悬空深度 + **被删除的环境内容高度**（替换 1 体素浮土便
    宜、删除 15 体素树冠昂贵——岸线因此绕开高柱，树得以完整立在水线上，
    而不是被砍成暴露地壳的残桩）。
  - ``D(0) = κ·w + max(0, surf − g)``：保持环境的代价（拓扑场说这里该有
    概念；地面低于概念面时留白会缺水）。
- 平滑项（缝可见度，体素单位）：相邻柱 a,b 标注不同 ⇒ 渲染在共享边上出
  现竖直台阶，代价取对称形式
  ``V = ½·(|surf_a − top_b| + |top_a − surf_b|)``。

缝自动沿「环境地面 ≈ 概念面」的等高线走——即**自然岸线**；高柱（树冠）
处 V 大，缝绕开它们（不砍树 ⇒ 无暴露地壳 ⇒ 无白环）。这是 submodular
二元能量，图割给出**全局最优**标注（不是贪心）。

硬约束：带芯（w > core_thresh）强制 L=1；区域（w>w_eps 膨胀 margin 柱）
外环强制 L=0。κ/ε/margin 为管线常量，无任何类别语义。

依赖 pymaxflow（Boykov–Kolmogorov）。柱数 ~10⁴ 量级，毫秒级求解。
"""

from __future__ import annotations

import numpy as np

_EPS_COST = 0.5


def seam_cut_labels(
    w_map: np.ndarray,
    surf: np.ndarray,
    bed: np.ndarray,
    env_surf: np.ndarray,
    ground: np.ndarray,
    *,
    core_thresh: float = 0.5,
    w_eps: float = 0.02,
    margin: int = 2,
    kappa: float = 16.0,
    delete_w: float = 0.1,
    big: float = 1e6,
) -> tuple[np.ndarray, dict]:
    """肩带逐柱归属的图割标注。

    Args:
        w_map: 拓扑场权重 [p0,p1]。
        surf: 概念面高度（放置面，如下凹型的 S−wδ）。
        bed: 概念柱底（水柱下端；用于浮空代价）。
        env_surf: 环境可见表面（柱顶；空柱应已由调用方回落到地面估计）。
        ground: 环境地面估计（NaN 应已填补）。
        core_thresh: 带芯阈值（强制 L=1）。
        w_eps: 区域界定阈值（w>w_eps 膨胀 margin 柱为求解域）。
        margin: 求解域外扩柱数（允许岸线略出墨迹，贴合自然地形的容错）。
        kappa: D(0) 的拓扑场权重系数（管线常量，体素单位）。
        delete_w: D(1) 中删除环境内容项的权重（管线常量）。0 = 墨迹即指令
            （带内环境内容全部让位，岸线只由浮空/缝可见度决定）；1 = 全额
            计费（高柱豁免优先，但建成区会把水道挤窄到只剩强制芯——
            demo34 入流段河道变窄被楼群遮挡的教训）。
    Returns:
        ``(L, info)``：L bool [p0,p1]（True=概念处理）；info 含能量与统计。
    """
    import maxflow
    from scipy.ndimage import binary_dilation, binary_erosion

    wm = np.asarray(w_map, dtype=np.float64)
    p0, p1 = wm.shape
    surf = np.asarray(surf, dtype=np.float64)
    bed = np.asarray(bed, dtype=np.float64)
    env = np.asarray(env_surf, dtype=np.float64)
    g = np.asarray(ground, dtype=np.float64)

    region = binary_dilation(wm > float(w_eps), iterations=int(margin))
    forced1 = wm > float(core_thresh)
    forced0 = region & ~binary_erosion(region) & ~forced1  # 区域外环（带芯优先）

    pts = np.argwhere(region)
    if len(pts) == 0:
        return np.zeros((p0, p1), dtype=bool), {"energy": 0.0, "n_label1": 0}
    pid = -np.ones((p0, p1), dtype=np.int64)
    pid[region] = np.arange(len(pts))

    x, y = pts[:, 0], pts[:, 1]
    d1 = (_EPS_COST + np.maximum(0.0, bed[x, y] - g[x, y])
          + float(delete_w) * np.maximum(0.0, env[x, y] - surf[x, y]))  # 浮空 + 删除环境内容
    d0 = float(kappa) * wm[x, y] + np.maximum(0.0, surf[x, y] - g[x, y])
    f1 = forced1[x, y]
    f0 = forced0[x, y]
    d0 = np.where(f1, big, d0)
    d1 = np.where(f1, 0.0, d1)
    d1 = np.where(f0, big, d1)
    d0 = np.where(f0, 0.0, d0)

    gr = maxflow.GraphFloat(len(pts), 4 * len(pts))
    gr.add_nodes(len(pts))
    # tedge(cap_source, cap_sink)：标 1（source 侧）付 cap_sink，标 0 付 cap_source
    for k in range(len(pts)):
        gr.add_tedge(k, float(d0[k]), float(d1[k]))
    for k in range(len(pts)):
        for dx, dy in ((1, 0), (0, 1)):
            nx, ny = x[k] + dx, y[k] + dy
            if 0 <= nx < p0 and 0 <= ny < p1 and region[nx, ny]:
                j = pid[nx, ny]
                v = 0.5 * (abs(surf[x[k], y[k]] - env[nx, ny])
                           + abs(env[x[k], y[k]] - surf[nx, ny]))
                gr.add_edge(k, j, v, v)

    energy = float(gr.maxflow())
    L = np.zeros((p0, p1), dtype=bool)
    seg = np.fromiter((gr.get_segment(k) for k in range(len(pts))),
                      dtype=np.int8, count=len(pts))
    L[x, y] = seg == 0  # source 侧 = 概念处理
    info = {
        "energy": energy,
        "n_label1": int(L.sum()),
        "n_forced1": int(f1.sum()),
        "n_forced0": int(f0.sum()),
        "n_region": int(len(pts)),
    }
    return L, info
