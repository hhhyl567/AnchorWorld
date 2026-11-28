"""持续同调（persistent homology）连续性度量——方向 C，纯测量、无类特化。

两个互补的 H0 度量：

1. ``surface_h0_barcode``：带域曲面的 **H0 条形码**。节点 = 带内柱，边 =
   4 邻接，边权 = |ΔS|（相邻柱曲面高差）。Kruskal 最小生成树的合并过程
   正是该边加权图**次水平集过滤**的 0 维持续同调：所有分量生于 0，死于
   合并高度。合并高度大 ⇒ 只有「爬过」这么大的高度跳变才能把两侧连起来
   ——即断带的位置与尺度。这是严格的拓扑不变量，不依赖任何类别语义。
2. ``occupancy_components`` + ``component_gap_distances``：概念占据体素集
   的 6 连通分量计数与分量间最小欧氏距离（断点的物理尺度）。
"""

from __future__ import annotations

import numpy as np


class _DSU:
    __slots__ = ("parent", "rank", "size")

    def __init__(self, n: int):
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=np.int8)
        self.size = np.ones(n, dtype=np.int64)

    def find(self, a: int) -> int:
        p = self.parent
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def surface_h0_barcode(S: np.ndarray, band: np.ndarray) -> dict:
    """带域曲面 S 在带掩码上的 H0 条形码（Kruskal = 次水平集过滤持续同调）。

    Returns:
        ``merges``: 合并事件列表 ``(height, (x1, y1), (x2, y2))``，按 height
        降序；height 即该连通分量对的「死亡时间」= 连接它们必须跨越的最小
        曲面跳变。``n_components``: 过滤终点（t=∞）的分量数 = 带本身的连
        通分量数。``summary``: max/p95/median 合并高度。
    """
    S = np.asarray(S, dtype=np.float64)
    band = np.asarray(band, dtype=bool)
    p0, p1 = S.shape
    pts = np.argwhere(band)
    if len(pts) == 0:
        return {"merges": [], "n_components": 0,
                "summary": {"max": 0.0, "p95": 0.0, "median": 0.0}}
    pid = -np.ones((p0, p1), dtype=np.int64)
    pid[band] = np.arange(len(pts))

    edges = []  # (weight, a, b)
    for k, (x, y) in enumerate(pts):
        for dx, dy in ((1, 0), (0, 1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < p0 and 0 <= ny < p1 and band[nx, ny]:
                edges.append((abs(S[x, y] - S[nx, ny]), k, pid[nx, ny]))
    edges.sort(key=lambda e: e[0])

    dsu = _DSU(len(pts))
    merges = []
    for wt, a, b in edges:
        if dsu.union(a, b):
            pa, pb = pts[a], pts[b]
            merges.append((float(wt), (int(pa[0]), int(pa[1])),
                           (int(pb[0]), int(pb[1]))))
    merges.sort(key=lambda m: -m[0])
    hs = np.array([m[0] for m in merges]) if merges else np.zeros(1)
    n_comp = int(sum(1 for k in range(len(pts)) if dsu.find(k) == k))
    return {
        "merges": merges,
        "n_components": n_comp,
        "summary": {
            "max": float(hs.max()),
            "p95": float(np.percentile(hs, 95)),
            "median": float(np.median(hs)),
        },
    }


def occupancy_components(coords: np.ndarray, *, z_lo: int = 0) -> dict:
    """体素集 6 连通分量（并查集，哈希邻居查询）。

    Args:
        coords: ``[N, 4]``（i, x, y, z）整数体素。
    Returns:
        ``n_components``、``sizes``（与 ``np.unique(comp_id)`` 根序对齐）、
        ``sizes_desc``（降序）、逐体素分量 id 数组 ``comp_id[N]``（与输入
        行对齐），供后续断点距离计算。
    """
    arr = np.asarray(coords, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] == 0:
        return {"n_components": 0, "sizes": np.zeros(0, dtype=np.int64),
                "sizes_desc": np.zeros(0, dtype=np.int64),
                "comp_id": np.zeros(0, dtype=np.int64)}
    # +2 填充：前向邻居（y+1 / z+1）的哈希不能溢出到下一维的桶里
    p1 = int(arr[:, 2].max()) + 2
    zr = int(arr[:, 3].max()) - z_lo + 2
    key = (arr[:, 1] * p1 + arr[:, 2]) * zr + (arr[:, 3] - z_lo)
    index_of = {int(k): i for i, k in enumerate(key)}
    dsu = _DSU(len(arr))
    x, y, z = arr[:, 1], arr[:, 2], arr[:, 3] - z_lo
    for i in range(len(arr)):
        for nk in (
            ((x[i] + 1) * p1 + y[i]) * zr + z[i],
            (x[i] * p1 + (y[i] + 1)) * zr + z[i],
            (x[i] * p1 + y[i]) * zr + z[i] + 1,
        ):
            j = index_of.get(int(nk))
            if j is not None:
                dsu.union(i, j)
    comp_id = np.fromiter((dsu.find(i) for i in range(len(arr))),
                          dtype=np.int64, count=len(arr))
    roots, sizes = np.unique(comp_id, return_counts=True)
    return {"n_components": len(roots),
            "sizes": sizes,                       # 与 np.unique(comp_id) 根序对齐
            "sizes_desc": np.sort(sizes)[::-1],
            "comp_id": comp_id}


def component_gap_distances(
    coords: np.ndarray,
    comp_id: np.ndarray,
    sizes: np.ndarray,
    *,
    min_size: int = 8,
    max_pairs: int = 64,
) -> list:
    """大分量两两最小欧氏距离（断点尺度）。返回 ``[(dist, rootA, rootB)]``
    升序，至多 ``max_pairs`` 对。``sizes`` 为 ``occupancy_components``
    返回的根序对齐分量大小。"""
    from scipy.spatial import cKDTree

    arr = np.asarray(coords, dtype=np.float64)
    roots = np.unique(comp_id)
    big = [r for r, s in zip(roots, sizes) if s >= min_size]
    if len(big) < 2:
        return []
    big = big[: int(np.sqrt(max_pairs * 2)) + 1]
    trees, pts_of = {}, {}
    for r in big:
        p = arr[comp_id == r][:, 1:4]
        pts_of[r] = p
        trees[r] = cKDTree(p)
    out = []
    for ii in range(len(big)):
        for jj in range(ii + 1, len(big)):
            ra, rb = big[ii], big[jj]
            d, idx = trees[ra].query(pts_of[rb], k=1)
            k = int(d.argmin())
            pa = pts_of[ra][int(idx[k])]
            pb = pts_of[rb][k]
            out.append((float(d[k]), int(ra), int(rb),
                        (float(pa[0]), float(pa[1]), float(pa[2])),
                        (float(pb[0]), float(pb[1]), float(pb[2]))))
    out.sort(key=lambda t: t[0])
    return out[:max_pairs]
