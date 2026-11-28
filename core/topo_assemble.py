"""形态库收割 + 曲线装配（v9 方案 A）：模型只提供形态库，布局由构造保证。

已论证采样无法保证连续（SMC/lookahead/cond_mix/SDEdit 全链阴性或触顶），
本模块把布局从采样换成构造：从概念供体世界收割连续 grown 段（中心线折线 +
逐柱相对高度剖面），沿地图带骨架的每条边把库段逐站位刚性对齐装配（2D 旋转
+ 平移、高度守恒），重叠并集，段间/交叉口形态学闭运算补缝。全部纯几何、
无类特例（抬高/下凹由 compose 侧群体极性机制对称处理——装配只搬运相对
地面高度的体素剖面，符号无关）。

坐标约定与 ``topo_compose`` 一致：coords [N,4]（batch, x, y, z）。
"""

from __future__ import annotations

import numpy as np

from .topo_compose import band_paths, estimate_ground_map, grown_column_grid


def _polyline_len(path: np.ndarray) -> float:
    if len(path) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _tangents(path: np.ndarray) -> np.ndarray:
    """中心差分切向角（弧度），端点前/后向。"""
    p = np.asarray(path, dtype=np.float64)
    n = len(p)
    if n < 2:
        return np.zeros(n)
    d = np.zeros_like(p)
    d[1:-1] = p[2:] - p[:-2]
    d[0] = p[1] - p[0]
    d[-1] = p[-1] - p[-2]
    return np.arctan2(d[:, 1], d[:, 0])


def resample_polyline(path: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """按弧长重采样折线，返回 (points [M,2], 弧长位置 s [M])。"""
    p = np.asarray(path, dtype=np.float64)
    if len(p) < 2:
        return p.copy(), np.zeros(len(p))
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total <= 0:
        return p[:1].copy(), np.zeros(1)
    n = max(2, int(np.ceil(total / step)) + 1)
    si = np.linspace(0.0, total, n)
    pts = np.stack(
        [np.interp(si, s, p[:, 0]), np.interp(si, s, p[:, 1])], axis=-1
    )
    return pts, si


class Segment:
    """收割的形态库段：中心线折线 + 逐柱相对地面体素剖面。"""

    def __init__(self, path, cols, length):
        self.path = path            # [L,2] float 中心线（供体世界坐标）
        self.cols = cols            # dict (x,y) -> np.ndarray z_rel（相对该柱地面）
        self.length = length        # 中心线弧长（体素）

    @property
    def n_cols(self):
        return len(self.cols)


def harvest_segments(
    coords,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    min_growth: float = 4.0,
    min_cols: int = 8,
) -> list[Segment]:
    """从概念世界收割连续 grown 段（8-连通分量 → 最长骨架路径为中心线）。

    段的柱剖面存**相对该柱地面**（p15 平滑基准）的体素高度；装配时再加到
    目标基准上——高度守恒、与 compose 的对齐语义一致。
    """
    from scipy.ndimage import label as _label

    arr = np.asarray(coords, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"coords shape {arr.shape} expected [N,4]")
    grown = grown_column_grid(
        arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k,
        min_growth=min_growth,
    )
    g = estimate_ground_map(arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k)
    lab, n = _label(grown, structure=np.ones((3, 3), dtype=int))
    # 每柱相对地面体素集
    col_zrel: dict[tuple[int, int], list[int]] = {}
    for x, y, z in zip(arr[:, 1], arr[:, 2], arr[:, 3]):
        if grown[x, y]:
            col_zrel.setdefault((int(x), int(y)), []).append(int(z) - int(round(g[x, y])))

    segs: list[Segment] = []
    for ci in range(1, n + 1):
        comp = lab == ci
        ncols = int(comp.sum())
        if ncols < int(min_cols):
            continue
        paths = band_paths(comp)
        if not paths:  # 退化分量（骨架化为空）：整列柱作散段（站位=最近点）
            pa = np.argwhere(comp).astype(np.float64)
            cols = {}
            for x, y in np.argwhere(comp):
                xy = np.array([x, y], dtype=np.float64)
                i = int(np.argmin(((pa - xy) ** 2).sum(axis=1)))
                key = (int(x), int(y))
                cols[key] = (float(i), xy - pa[i], np.asarray(sorted(col_zrel[key])))
            segs.append(Segment(pa, cols, float(ncols)))
            continue
        path = max(paths, key=len)
        pa = np.asarray(path, dtype=np.float64)
        cols = {}
        # 逐柱挂到最近中心线站位
        P = pa  # [L,2]
        for x, y in np.argwhere(comp):
            xy = np.array([x, y], dtype=np.float64)
            d2 = ((P - xy) ** 2).sum(axis=1)
            i = int(np.argmin(d2))
            key = (int(x), int(y))
            cols[key] = (
                float(i),                      # 站位（中心线 index）
                xy - P[i],                     # 横向偏移向量
                np.asarray(sorted(col_zrel[key])),  # 相对地面体素高度
            )
        segs.append(Segment(pa, cols, _polyline_len(pa)))
    return segs


def assemble_band(
    edges: list[list[tuple[int, int]]],
    library: list[Segment],
    *,
    z_ref: int = 26,
    step: float = 1.0,
    seed: int = 0,
    grid_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """沿骨架边装配库段 → 概念世界 coords [M,4]（z = z_ref + 相对高度）。

    每条边：优先取内在长度 ≥ 边长的段（浪费最小者）；不够长则多段搭接
    （重叠站位并集）。逐站位刚性对齐：段切向 → 边切向的 2D 旋转 + 平移。
    """
    if not library:
        raise ValueError("library is empty")
    rng = np.random.default_rng(seed)  # 预留（当前选择确定性）
    del rng
    out: dict[tuple[int, int], set[int]] = {}

    for edge in edges:
        ea = np.asarray(edge, dtype=np.float64)
        L = _polyline_len(ea)
        if L < 1e-6:
            continue
        epts, es = resample_polyline(ea, step=step)
        et = _tangents(epts)
        # 选段：能覆盖边长的最小段；否则最长段搭接
        spliced: list[tuple[Segment, float]] = []  # (seg, 该段覆盖的边弧长起点的)
        remaining = L
        s_cursor = 0.0
        lib_sorted = sorted(library, key=lambda s: s.length)
        while remaining > 1e-6:
            long_enough = [s for s in lib_sorted if s.length >= remaining]
            if long_enough:
                seg = long_enough[0]
                spliced.append((seg, s_cursor))
                break
            seg = max(library, key=lambda s: s.length)
            spliced.append((seg, s_cursor))
            s_cursor += seg.length
            remaining = L - s_cursor
        for seg, s0 in spliced:
            sp = np.asarray(seg.path, dtype=np.float64)
            st = _tangents(sp)
            for (x, y), (si, off, zrel) in seg.cols.items():
                i = int(round(si))
                i = min(max(i, 0), len(sp) - 1)
                # 段内弧长 → 边上的目标弧长
                s_seg = np.linalg.norm(np.diff(sp, axis=0), axis=1).cumsum()
                s_at = float(s_seg[i - 1]) if i > 0 else 0.0
                s_edge = s0 + s_at
                if s_edge > es[-1] + 1e-6:
                    continue
                # 边上目标点：线性插值
                k = int(np.searchsorted(es, s_edge, side="right")) - 1
                k = min(max(k, 0), len(es) - 2)
                frac = (s_edge - es[k]) / max(es[k + 1] - es[k], 1e-9)
                target = epts[k] * (1 - frac) + epts[k + 1] * frac
                dtheta = et[k] - st[i]
                c, sn = np.cos(dtheta), np.sin(dtheta)
                rot = np.array([[c, -sn], [sn, c]]) @ off
                col = (int(round(target[0] + rot[0])), int(round(target[1] + rot[1])))
                if grid_shape is not None and not (
                    0 <= col[0] < grid_shape[0] and 0 <= col[1] < grid_shape[1]
                ):
                    continue  # 旋转出界丢弃
                out.setdefault(col, set()).update(int(z_ref + z) for z in zrel)

    coords = np.zeros((sum(len(v) for v in out.values()), 4), dtype=np.int64)
    i = 0
    for (x, y), zs in out.items():
        for z in sorted(zs):
            coords[i] = (0, x, y, z)
            i += 1
    return coords


def close_planar_gaps(
    coords: np.ndarray,
    band_mask: np.ndarray,
    *,
    iterations: int = 1,
    z_ref: int = 26,
    fill_within_band: bool = False,
    default_height: int = 8,
) -> np.ndarray:
    """段间/交叉口补缝：grown 平面掩膜闭运算，新增柱填 [z_ref, 邻居中位柱顶]。

    只补带内（band_mask=True 处），纯几何闭运算。``fill_within_band=True``
    时进一步把带内全部未占柱填到邻居中位柱顶（收割段只有骨架宽、带宽覆盖
    靠它），孤立柱用 ``z_ref + default_height``。
    """
    from scipy.ndimage import binary_closing, label as _label

    arr = np.asarray(coords, dtype=np.int64)
    X, Y = band_mask.shape
    occ = np.zeros((X, Y), dtype=bool)
    if arr.shape[0]:
        occ[arr[:, 1], arr[:, 2]] = True
    closed = binary_closing(occ, structure=np.ones((3, 3)), iterations=int(iterations))
    new_cols = closed & ~occ & band_mask
    if fill_within_band:
        new_cols = (closed & ~occ & band_mask) | (~closed & band_mask)
    if not bool(new_cols.any()):
        return arr
    # 邻居中位柱顶
    top = np.full((X, Y), np.nan)
    if arr.shape[0]:
        np.maximum.at(top, (arr[:, 1], arr[:, 2]), arr[:, 3])
        top[np.isfinite(top) == False] = np.nan
    add = []
    for x, y in np.argwhere(new_cols):
        nb = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < X and 0 <= ny < Y and np.isfinite(top[nx, ny]):
                    nb.append(top[nx, ny])
        t = int(round(float(np.median(nb)))) if nb else z_ref + int(default_height)
        add.extend([(0, x, y, z) for z in range(z_ref, t + 1)])
    if not add:
        return arr
    return np.concatenate([arr, np.asarray(add, dtype=np.int64)], axis=0)


def segment_top_jitter(seg: Segment) -> float:
    """段中心线相邻站位的柱顶（相对地面）跳变中位数——碎段判据。

    只依赖段几何统计（无类分支）：连续墙段相邻柱高相近，碎石段 zigzag。
    """
    # 站位 → 柱顶（相对地面 max z_rel；同站位多柱取横向最大）
    by_station: dict[int, float] = {}
    for _col, (si, _off, zrel) in seg.cols.items():
        if len(zrel) == 0:
            continue
        i = int(round(si))
        by_station[i] = max(by_station.get(i, -1e9), float(zrel.max()))
    keys = sorted(by_station)
    if len(keys) < 3:
        return 0.0
    tops = np.array([by_station[k] for k in keys])
    return float(np.median(np.abs(np.diff(tops))))
