"""v9 几何双世界复合（geo_compose）：基准对齐 + 按软权重生长/替换。

外观语义在 SLAT、宏观立体形态在 SS（见 开发/topo_explore.md 交接）。本模块把
「环境 SS 世界」与「纯概念 SS 世界」在**体素坐标层**复合，让概念（道路/河流/
城墙 …）的立体形态只按拓扑软权重 ``w ∈ [0,1]`` 在带内长出来：

1. 每列地面 ``ground(col)`` = 该列占据 z 的低百分位（默认 p15），平面网格上
   做 k×k 均值平滑；空列用全局默认（有效列中位数）填充。
2. 基准对齐：概念体素相对高 ``h = z − g_con(col)``，放置到 ``z' = g_env(col) + h``。
3. 软权重复合（逐列，w = 骨架距离权重）：
   - 环境体素 ``e = z − g_env(col)``：``e ≤ 0`` 必保留；``e > 0`` 保留 iff
     ``e ≤ (1−w)·e_max(col)`` —— w→1 时环境地表以上逐步让位。概念在该柱
     **无生长**（空柱 / w≈0）时环境不让位，避免让位后留洞。
   - 概念体素：``h ≥ 0`` 保留 iff ``h ≤ w·h_max(col)``（从地面向上生长）；
     ``h < 0``（下凹型概念）保留 iff ``h ≥ w·h_min(col)``。
   - 生长出的概念柱顶 > g_env 时把 [g_env, 柱顶] 实心填满（防悬空/白洞）；
     柱顶 < g_env（沟渠类）不填。
4. z' clamp 到 [z_lo, z_hi]，去重输出。

算子对任意概念类**统一**：不含任何按类的符号开关/特例分支——概念自己（经其
SS 世界的几何）决定它是抬高还是下凹，算子只做基准对齐与按 w 生长/替换。
全程 training-free（纯 numpy 坐标操作，不进采样循环）。

coords 约定：``[N,4]`` int，列 0=batch（恒 0），列 1,2=平面，列 3=竖直 z。
"""

from __future__ import annotations

import numpy as np

# 权重 ≤ 该值视为"无概念贡献"（带外严格不变）。
W_EPS = 1e-6

# 地面估计方法全局开关：pipeline 在 compose 前按 geo.ground_method 设置一次
# （单进程单次生成，避免给 ~20 个内部调用点逐个穿参）。默认 "pct" 行为不变。
_GROUND_METHOD = "pct"


def set_ground_method(method: str) -> None:
    global _GROUND_METHOD
    if method not in ("pct", "pmf"):
        raise ValueError(f"unknown ground method {method!r} (expect pct|pmf)")
    _GROUND_METHOD = method


def _as_np4(coords) -> np.ndarray:
    import torch

    if torch.is_tensor(coords):
        coords = coords.detach().cpu().numpy()
    arr = np.asarray(coords)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"coords shape {arr.shape} expected [N,4]")
    return arr.astype(np.int64, copy=False)


def _check_w(w: np.ndarray, n: int, name: str) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    if w.shape[0] != n:
        raise ValueError(f"{name} length {w.shape[0]} != coords N={n}")
    return np.clip(w, 0.0, 1.0)


def estimate_ground_map(
    coords,
    grid_shape: tuple[int, int],
    *,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    default_ground: float | None = None,
    method: str | None = None,
) -> np.ndarray:
    """Per-column ground height map ``[P0, P1]`` (float, in voxel z units).

    ``ground(col)`` = the ``ground_pct`` low percentile ("lower" rank) of the
    column's occupied z values; empty columns take ``default_ground`` (default:
    median of valid columns); the map is then ``smooth_k``×``smooth_k`` mean
    smoothed (``smooth_k <= 1`` disables smoothing).

    ``method="pmf"`` 时改走渐进形态学滤波（``estimate_ground_map_pmf``，
    ``ground_pct`` 充当其 ``base_pct``）；``method=None`` 跟随
    ``set_ground_method`` 的全局设置（默认 "pct"）。
    """
    method = method or _GROUND_METHOD
    if method == "pmf":
        return estimate_ground_map_pmf(
            coords, grid_shape, base_pct=ground_pct, smooth_k=smooth_k,
            default_ground=default_ground,
        )
    if method != "pct":
        raise ValueError(f"unknown ground method {method!r} (expect pct|pmf)")
    from scipy.ndimage import uniform_filter

    arr = _as_np4(coords)
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    if p0 < 1 or p1 < 1:
        raise ValueError(f"grid_shape {grid_shape} must be positive")
    if not (0.0 < ground_pct <= 100.0):
        raise ValueError("ground_pct must be in (0, 100]")

    g = np.full((p0, p1), np.nan, dtype=np.float64)
    if arr.shape[0] > 0:
        x = np.clip(arr[:, 1], 0, p0 - 1)
        y = np.clip(arr[:, 2], 0, p1 - 1)
        z = arr[:, 3].astype(np.float64)
        key = x * p1 + y
        order = np.lexsort((z, key))  # 主键柱、次键 z 升序（柱内百分位需要有序）
        ks, zs = key[order], z[order]
        uniq, start = np.unique(ks, return_index=True)
        end = np.append(start[1:], len(ks))
        n = end - start
        rank = np.floor((ground_pct / 100.0) * (n - 1)).astype(np.int64)
        g[uniq // p1, uniq % p1] = zs[start + rank]

    valid = np.isfinite(g)
    if default_ground is None:
        default_ground = float(np.median(g[valid])) if bool(valid.any()) else 0.0
    g[~valid] = float(default_ground)
    if int(smooth_k) > 1:
        g = uniform_filter(g, size=int(smooth_k), mode="nearest")
    return g


def _open2d(f: np.ndarray, w: int) -> np.ndarray:
    """方形平坦结构元的形态学开运算（min/max 滤波沿轴可分离，精确等价）。"""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d

    e = minimum_filter1d(minimum_filter1d(f, w, axis=0, mode="nearest"),
                         w, axis=1, mode="nearest")
    return maximum_filter1d(maximum_filter1d(e, w, axis=0, mode="nearest"),
                            w, axis=1, mode="nearest")


def estimate_ground_map_pmf(
    coords,
    grid_shape: tuple[int, int],
    *,
    base_pct: float = 15.0,
    smooth_k: int = 5,
    default_ground: float | None = None,
    windows: tuple[int, ...] = (3, 7, 15, 31),
    dh0: float = 1.0,
    dh_slope: float = 0.24,
    dh_max: float = 8.0,
) -> np.ndarray:
    """渐进形态学滤波（PMF, Zhang et al. 2003）地面估计，替换逐柱百分位。

    逐柱低百分位只在「柱内」鲁棒：悬空几何（浮岛树冠、桥板、稀疏伪柱）的
    柱底百分位就是悬空物本身——地面被高估，进而带面 B、切割线、生长度量
    全部跟着抬。PMF 在**空间域**渐进判别：以百分位柱底为初始曲面，用递增
    窗口做形态学开运算（opening 移除窄于窗口的凸起），柱底高出开运算曲面
    超过阈值 dh_k 者判为非地面、压回开运算值；阈值随窗口按坡度放宽
    ``dh_k = min(dh0 + dh_slope·(w_k − w_{k−1}), dh_max)``——真实地形缓坡在
    大窗口下高差线性增长而得以保留，只有「突变窄高块」（悬空物/独柱）被削。

    Args:
        base_pct: 初始曲面的柱内低百分位（沿用 ground_pct 语义，防柱内
            地下伪影——PMF 只负责空间域，柱内鲁棒性仍靠百分位）。
        windows: 递增窗口序列（体素），应覆盖最大「非地面块」的平面尺寸。
        dh0 / dh_slope / dh_max: 高差阈值基数 / 坡度系数 / 上限（体素）。
        其余参数与 ``estimate_ground_map`` 同义；空列先最近邻填补再平滑。
    """
    from scipy.ndimage import distance_transform_edt, uniform_filter

    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    raw = estimate_ground_map(coords, grid_shape, ground_pct=base_pct,
                              smooth_k=1, default_ground=np.nan, method="pct")
    trusted = np.isfinite(raw)
    if not trusted.any():
        return np.zeros((p0, p1), dtype=np.float64) + float(default_ground or 0.0)

    fill_idx = distance_transform_edt(~trusted, return_distances=False,
                                      return_indices=True)
    z = raw[fill_idx[0], fill_idx[1]]  # 全场初始曲面（空列=最近可信柱）

    prev_w = 1
    for w_k in windows:
        w_k = int(w_k)
        if w_k <= 1:
            continue
        dh_k = min(dh0 + dh_slope * (w_k - prev_w), dh_max)
        opened = _open2d(z, w_k)
        flag = trusted & (z - opened > dh_k)
        z[flag] = opened[flag]
        prev_w = w_k

    # 空列跟随滤波后的最近可信柱（而非初始曲面）
    z[~trusted] = z[fill_idx[0][~trusted], fill_idx[1][~trusted]]

    if default_ground is None:
        default_ground = float(np.median(z[trusted]))
    z[~np.isfinite(z)] = float(default_ground)
    if int(smooth_k) > 1:
        z = uniform_filter(z, size=int(smooth_k), mode="nearest")
    return z


def band_growth_coverage(
    coords,
    weights,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    band_thresh: float = 0.5,
    min_growth: float = 4.0,
) -> dict:
    """带内柱生长覆盖率：通用（类别无关）概念 SS 质量指标。

    对每根占据柱取 ``h_max(col) = max(z) − ground(col)``；带内柱（柱平均
    权重 > ``band_thresh``）中 ``h_max ≥ min_growth`` 的比例即覆盖率。
    只依赖地图软权重与该概念自己的 SS 输出，不含任何类别特例。

    Returns:
        ``{"coverage", "n_band_cols", "n_grown", "h_max_median", "h_max_p90"}``.
    """
    arr = _as_np4(coords)
    w = _check_w(weights, arr.shape[0], "weights")
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    g = estimate_ground_map(
        arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )
    if arr.shape[0] == 0:
        return {
            "coverage": 0.0, "n_band_cols": 0, "n_grown": 0,
            "h_max_median": float("nan"), "h_max_p90": float("nan"),
        }
    x = np.clip(arr[:, 1], 0, p0 - 1)
    y = np.clip(arr[:, 2], 0, p1 - 1)
    h = arr[:, 3].astype(np.float64) - g[x, y]
    key = x * p1 + y
    h_max = np.full(p0 * p1, -np.inf, dtype=np.float64)
    w_sum = np.zeros(p0 * p1, dtype=np.float64)
    cnt = np.zeros(p0 * p1, dtype=np.float64)
    np.maximum.at(h_max, key, h)
    np.add.at(w_sum, key, w)
    np.add.at(cnt, key, 1.0)
    occ = cnt > 0
    band = occ & (w_sum / np.maximum(cnt, 1.0) > float(band_thresh))
    n_band = int(band.sum())
    if n_band == 0:
        return {
            "coverage": 0.0, "n_band_cols": 0, "n_grown": 0,
            "h_max_median": float("nan"), "h_max_p90": float("nan"),
        }
    hb = h_max[band]
    grown = hb >= float(min_growth)
    return {
        "coverage": float(grown.mean()),
        "n_band_cols": n_band,
        "n_grown": int(grown.sum()),
        "h_max_median": float(np.median(hb)),
        "h_max_p90": float(np.percentile(hb, 90)),
    }


def compose_geometry(
    env_coords,
    concept_coords,
    env_w,
    concept_w,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    fill: bool = True,
    max_dig: float | None = None,
    z_lo: int = 0,
    z_hi: int = 63,
    return_prov: bool = False,
) -> np.ndarray:
    """Compose one concept SS world into the environment world.

    ``return_prov=True`` 时返回 ``(coords, prov)``：``prov [X,Y,Z]`` int8
    逐体素来源（1=概念保留体素与地壳以上的 fill；0=环境）。

    Args:
        env_coords / concept_coords: ``[N,4]`` int voxel coords (same world).
        env_w / concept_w: per-voxel soft weights ``w ∈ [0,1]`` (constant per
            planar column in practice — e.g. skeleton-distance weights).
        grid_shape: planar voxel grid ``(P0, P1)``.
        fill: solid-fill ``[floor(g_env), top]`` for grown concept columns whose
            top rises above the environment ground.
        max_dig: 概念体素放置在 ``g_env(col) − max_dig`` 处封顶下挖深度
            （防止概念世界地基/根须穿出环境底板垂成"冰锥"；None=不限）。
            对所有概念类统一适用。

    Returns:
        composed ``[M,4]`` int64 coords (sorted, deduplicated, batch col = 0).
    """
    env = _as_np4(env_coords)
    con = _as_np4(concept_coords)
    w_env = _check_w(env_w, env.shape[0], "env_w")
    w_con = _check_w(concept_w, con.shape[0], "concept_w")
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    z_lo, z_hi = int(z_lo), int(z_hi)
    if z_hi < z_lo:
        raise ValueError("z_hi must be >= z_lo")

    g_env = estimate_ground_map(
        env, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )
    g_con = estimate_ground_map(
        con, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )

    # 概念先在各自柱内生长/下挖；环境让位规则需要知道哪些柱真有概念生长
    # （概念空柱处环境若让位会留下洞）。
    p0i, p1i = p0, p1
    has_con = np.zeros((p0i, p1i), dtype=bool)
    con_kept_z: np.ndarray | None = None
    con_kept_xy: tuple[np.ndarray, np.ndarray] | None = None
    if con.shape[0] > 0:
        cx0 = np.clip(con[:, 1], 0, p0i - 1)
        cy0 = np.clip(con[:, 2], 0, p1i - 1)
        h0 = con[:, 3].astype(np.float64) - g_con[cx0, cy0]
        h_max0 = np.full((p0i, p1i), -np.inf, dtype=np.float64)
        h_min0 = np.full((p0i, p1i), np.inf, dtype=np.float64)
        np.maximum.at(h_max0, (cx0, cy0), h0)
        np.minimum.at(h_min0, (cx0, cy0), h0)
        hm0 = np.maximum(h_max0[cx0, cy0], 0.0)
        hn0 = np.minimum(h_min0[cx0, cy0], 0.0)
        active0 = w_con > W_EPS
        keep_con0 = active0 & (
            ((h0 >= 0.0) & (h0 <= w_con * hm0)) | ((h0 < 0.0) & (h0 >= w_con * hn0))
        )
        if bool(keep_con0.any()):
            has_con[cx0[keep_con0], cy0[keep_con0]] = True
            con_kept_z = np.clip(np.rint(g_env[cx0, cy0] + h0), z_lo, z_hi)
            if max_dig is not None:
                dig_floor = np.floor(g_env[cx0, cy0]) - float(max_dig)
                con_kept_z = np.maximum(con_kept_z, dig_floor)
                con_kept_z = np.clip(con_kept_z, z_lo, z_hi)
            con_kept_xy = (cx0, cy0)

    parts: list[np.ndarray] = []

    # ── 环境：地表以下必保留，地表以上按 (1−w) 让位；概念无生长的柱不让位 ──
    if env.shape[0] > 0:
        ex = np.clip(env[:, 1], 0, p0i - 1)
        ey = np.clip(env[:, 2], 0, p1i - 1)
        e = env[:, 3].astype(np.float64) - g_env[ex, ey]
        e_max = np.full((p0i, p1i), -np.inf, dtype=np.float64)
        np.maximum.at(e_max, (ex, ey), e)
        em = np.maximum(e_max[ex, ey], 0.0)
        keep_env = (e <= 0.0) | (e <= (1.0 - w_env) * em) | (~has_con[ex, ey])
        parts.append(env[keep_env])

    # ── 概念：基准对齐后按 w 生长（h≥0）/ 下挖（h<0） ──────────────────────
    top = np.full((p0i, p1i), -np.inf, dtype=np.float64)  # kept concept column tops
    if con_kept_z is not None:
        kc = keep_con0
        z_new = con_kept_z[kc]
        c_new = con[kc].copy()
        c_new[:, 3] = z_new.astype(np.int64)
        parts.append(c_new)
        np.maximum.at(top, (cx0[kc], cy0[kc]), z_new)

    # ── 实心填充：柱顶 > g_env 的柱把 [floor(g_env), top] 填满 ─────────────
    if fill and np.isfinite(top).any():
        fill_mask = top > g_env
        if bool(fill_mask.any()):
            cols = np.argwhere(fill_mask)
            lo = np.floor(g_env[cols[:, 0], cols[:, 1]]).astype(np.int64)
            hi = top[cols[:, 0], cols[:, 1]].astype(np.int64)
            lo = np.clip(lo, z_lo, z_hi)
            hi = np.clip(hi, z_lo, z_hi)
            cnt = np.maximum(hi - lo + 1, 0)
            total = int(cnt.sum())
            if total > 0:
                fx = np.repeat(cols[:, 0], cnt)
                fy = np.repeat(cols[:, 1], cnt)
                starts = np.repeat(lo, cnt)
                offs = np.arange(total, dtype=np.int64) - np.repeat(
                    np.cumsum(cnt) - cnt, cnt
                )
                fz = starts + offs
                fill_arr = np.stack(
                    [np.zeros(total, dtype=np.int64), fx, fy, fz], axis=1
                )
                parts.append(fill_arr)

    if not parts:
        if return_prov:
            return (
                np.zeros((0, 4), dtype=np.int64),
                np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8),
            )
        return np.zeros((0, 4), dtype=np.int64)
    out = np.concatenate(parts, axis=0)
    out[:, 1] = np.clip(out[:, 1], 0, p0 - 1)
    out[:, 2] = np.clip(out[:, 2], 0, p1 - 1)
    out[:, 3] = np.clip(out[:, 3], z_lo, z_hi)
    key = (out[:, 1] * p1 + out[:, 2]) * (z_hi - z_lo + 1) + (out[:, 3] - z_lo)
    uniq = np.unique(key)
    res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
    res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
    res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
    res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
    if return_prov:
        prov = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
        if con_kept_z is not None:
            kc = keep_con0
            cxk, cyk = cx0[kc], cy0[kc]
            prov[cxk, cyk, con_kept_z[kc].astype(np.int64) - z_lo] = 1
        if fill and np.isfinite(top).any():
            fmask = top > g_env
            fcols = np.argwhere(fmask)
            for x, y in fcols:
                lo = max(int(np.floor(g_env[x, y])) + 1, z_lo)
                hi = min(int(top[x, y]), z_hi)
                if hi >= lo:
                    prov[x, y, lo - z_lo : hi - z_lo + 1] = 1
        return res, prov
    return res


def band_continuity_ratio(
    coords,
    planar_w,
    *,
    band_thresh: float = 0.5,
) -> dict:
    """带内占据柱的连续性：最大 8-连通分量大小 / 带柱总数。

    只依赖地图带场与占据（无类特例、无梯度）。20 根孤立柱（cont≈1/N）与
    一段 20 连柱（cont≈20/N）在该指标下严格区分——把"连续"变成可优化的
    目标。空带（无带柱）返回 0。

    Args:
        coords: ``[N,4]`` 体素 coords（平面列 1,2）或 ``[X,Y]`` bool 占据网格。
        planar_w: ``[X,Y]`` float 完整平面带软权重图（骨架距离场）。

    Returns:
        ``{"cont_ratio", "largest_comp", "n_band_cols", "n_occ_band_cols",
        "occ_frac", "largest_hole"}``；``largest_hole`` = 带内未占据柱的最大
        8-连通空洞大小（断口长度口径，越小越好）。
    """
    from scipy.ndimage import label

    pw = np.asarray(planar_w, dtype=np.float64)
    p0, p1 = pw.shape
    arr = np.asarray(coords)
    if arr.ndim == 2 and tuple(arr.shape) == (p0, p1):
        occ = np.asarray(arr, dtype=bool)
    else:
        arr = _as_np4(coords)
        occ = np.zeros((p0, p1), dtype=bool)
        if arr.shape[0] > 0:
            occ[np.clip(arr[:, 1], 0, p0 - 1), np.clip(arr[:, 2], 0, p1 - 1)] = True
    band = pw > float(band_thresh)
    n_band = int(band.sum())
    if n_band == 0:
        return {
            "cont_ratio": 0.0, "largest_comp": 0, "n_band_cols": 0,
            "n_occ_band_cols": 0, "occ_frac": 0.0, "largest_hole": 0,
        }
    st8 = np.ones((3, 3), dtype=int)
    occ_band = band & occ
    n_occ = int(occ_band.sum())
    lab, n_comp = label(occ_band, structure=st8)
    largest = int(np.bincount(lab.ravel())[1:].max()) if n_comp else 0
    hole = band & ~occ
    hlab, n_hole = label(hole, structure=st8)
    largest_hole = int(np.bincount(hlab.ravel())[1:].max()) if n_hole else 0
    return {
        "cont_ratio": float(largest / n_band),
        "largest_comp": largest,
        "n_band_cols": n_band,
        "n_occ_band_cols": n_occ,
        "occ_frac": float(n_occ / n_band),
        "largest_hole": largest_hole,
    }


def grown_column_grid(
    coords,
    grid_shape: tuple[int, int],
    *,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    min_growth: float = 4.0,
) -> np.ndarray:
    """``[X, Y]`` bool：柱内最大相对高 ``h_max ≥ min_growth`` 的"生长柱"。

    与 ``band_growth_coverage`` 同一地面估计与阈值语义；连续性指标作用于
    该网格（而非全占据网格——概念世界的地面板几乎铺满带内柱，全占据口径
    无判别力）。
    """
    arr = _as_np4(coords)
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    grown = np.zeros((p0, p1), dtype=bool)
    if arr.shape[0] == 0:
        return grown
    g = estimate_ground_map(
        arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )
    x = np.clip(arr[:, 1], 0, p0 - 1)
    y = np.clip(arr[:, 2], 0, p1 - 1)
    h = arr[:, 3].astype(np.float64) - g[x, y]
    h_max = np.full((p0, p1), -np.inf, dtype=np.float64)
    np.maximum.at(h_max, (x, y), h)
    return h_max >= float(min_growth)


def compose_geometry_union(
    env_coords,
    donor_coords_list,
    env_w,
    donor_ws,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    fill: bool = True,
    max_dig: float | None = None,
    select: str = "polarity",
    band_thresh: float = 0.5,
    switch_penalty: float = 3.0,
    jump_weight: float = 0.5,
    height_weight: float = 0.3,
    lateral_inherit: bool = False,
    bridge_max_span: int = 0,
    z_lo: int = 0,
    z_hi: int = 63,
    return_prov: bool = False,
) -> tuple:
    """多供体并集复合：K 个概念世界按柱取并集，替代"选一个最优世界"。

    语义与 :func:`compose_geometry` 逐柱一致（同一地面估计、同一生长/下挖/
    让位/fill/max_dig 规则），唯一区别是概念体素来源：每柱从供体集中按
    ``select`` 规则选一个供体；无供体的柱不留概念体素（空洞如实保留，环境
    因"无生长不让位"规则不受损）。各供体的地面估计独立（各自 p15），不共享。
    ``select``：
      - ``"polarity"``（默认）：先按群体统计判该类极性。实测教训：以概念
        **自身地面**为基准的有符号偏离对下凹类也偏正（p15 地面落在板底，
        水面仍在其上）——"抬高 vs 下凹"的语义参照物是**被替换的环境地
        形**。故极性 = 概念带内柱顶偏离（top_dev）的 q90 是否超过环境在
        同批柱上离地高度（e_max）的 q90（尾部口径抗离群：单根杂柱翻不动
        q90）。极性 +1（抬高型）逐柱取柱顶最高者（与 max_height 严格同
        效）；极性 −1（下凹型）先剔除 top_dev 超过类内 q95 的尾部杂柱
        （下凹类里的"长高杂柱"= 反向供体），其余取放置后柱面最低者；
        **整柱无合格供体 → 当无供体处理留空**（环境保留）。
      - ``"max_height"``：逐柱取放置后柱顶最高者（v1 对照）。
      - ``"dp"``：沿带骨架路径做 Viterbi DP 供体指派（emission 沿极性方向
        的高度偏好，transition = 柱顶跳变 + 切换惩罚；候选集与 polarity
        相同，含下凹型的尾部杂柱剔除）。交叉口列被多条路径覆盖时后者覆盖
        前者（记录在案的近似）。
    ``bridge_max_span`` > 0 时，对带内无供体柱沿骨架做小空洞桥接（两侧最
    近已供柱柱顶线性插值，段长 ≤ max_span，端点侧平推；插值的是放置后
    柱面，极性无关的同一语义）。桥接柱在 donor_id 里标 −2。

    Returns:
        ``(coords, donor_id)``：复合 ``[M,4]`` int64 coords；``donor_id``
        ``[X,Y]`` int32，带内各柱的选中供体序号（-1 = 无供体，−2 = 桥接
        柱），供接缝分析。``return_prov=True`` 时追加第三项 ``prov``：
        ``[X,Y,Z]`` int8 逐体素来源（1 = 概念：供体/fill/桥接；0 = 环境），
        供 SLAT provenance 条件（概念条件只作用于真正来自概念供体的体素，
        柱内下段环境基座与上段概念生长由此区分）。同体素环境/概念重叠时
        概念覆盖。
    """
    if len(donor_coords_list) == 0:
        raise ValueError("donor_coords_list must be non-empty")
    if len(donor_ws) != len(donor_coords_list):
        raise ValueError("donor_ws length must match donor_coords_list")
    select = str(select).lower()
    if select not in ("polarity", "max_height", "dp"):
        raise ValueError(f"select must be polarity|max_height|dp, got {select!r}")
    K = len(donor_coords_list)
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])

    env = _as_np4(env_coords)
    w_env = _check_w(env_w, env.shape[0], "env_w")
    g_env = estimate_ground_map(
        env, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
    )

    # ── 逐供体：独立地面估计 + 与 compose_geometry 相同的保留/对齐规则 ──────
    top_k = np.full((K, p0, p1), -np.inf, dtype=np.float64)  # 各供体各柱柱顶 z'
    top_dev = np.full((K, p0, p1), -np.inf, dtype=np.float64)  # 最高保留 h（概念系）
    bot_dev = np.full((K, p0, p1), np.inf, dtype=np.float64)  # 最深保留 h（概念系）
    kept_parts: list[np.ndarray] = []   # 保留概念体素（含供体 id 列）
    donor_of: list[np.ndarray] = []
    for d, (cd, wd) in enumerate(zip(donor_coords_list, donor_ws)):
        con = _as_np4(cd)
        w_con = _check_w(wd, con.shape[0], f"donor_ws[{d}]")
        if con.shape[0] == 0:
            continue
        g_con = estimate_ground_map(
            con, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k
        )
        cx = np.clip(con[:, 1], 0, p0 - 1)
        cy = np.clip(con[:, 2], 0, p1 - 1)
        h = con[:, 3].astype(np.float64) - g_con[cx, cy]
        h_max = np.full((p0, p1), -np.inf, dtype=np.float64)
        h_min = np.full((p0, p1), np.inf, dtype=np.float64)
        np.maximum.at(h_max, (cx, cy), h)
        np.minimum.at(h_min, (cx, cy), h)
        hm = np.maximum(h_max[cx, cy], 0.0)
        hn = np.minimum(h_min[cx, cy], 0.0)
        active = w_con > W_EPS
        keep = active & (((h >= 0.0) & (h <= w_con * hm)) | ((h < 0.0) & (h >= w_con * hn)))
        if not bool(keep.any()):
            continue
        z_new = np.rint(g_env[cx, cy] + h)
        if max_dig is not None:
            dig_floor = np.floor(g_env[cx, cy]) - float(max_dig)
            z_new = np.maximum(z_new, dig_floor)
        z_new = np.clip(z_new, z_lo, z_hi)
        kc = con[keep].copy()
        kc[:, 3] = z_new[keep].astype(np.int64)
        kept_parts.append(kc)
        donor_of.append(np.full(int(keep.sum()), d, dtype=np.int64))
        kcx, kcy = cx[keep], cy[keep]
        np.maximum.at(top_k[d], (kcx, kcy), z_new[keep])
        np.maximum.at(top_dev[d], (kcx, kcy), h[keep])
        np.minimum.at(bot_dev[d], (kcx, kcy), h[keep])

    # ── 群体极性（仅 polarity 模式）：概念尾部高度 vs 环境尾部高度 ─────────
    # 实测教训（2026-10-04）：以概念自身地面为基准的偏离对下凹类也偏正
    # （p15 地面落在板底），不能表达"下凹"；改用环境参照的尾部口径。
    polarity = +1
    if select in ("polarity", "dp"):
        band_cols = np.isfinite(top_dev).any(axis=0)  # 任供体有保留体素的柱
        n_band = int(band_cols.sum())
        if n_band == 0:
            print("[union] polarity: 无带内供体柱，默认 +1")
        else:
            con_q90 = float(
                np.percentile(top_dev[:, band_cols][np.isfinite(top_dev[:, band_cols])], 90)
            )
            # 环境在同批柱上的离地高度 e_max（相对 g_env）
            e_max = np.full((p0, p1), -np.inf, dtype=np.float64)
            if env.shape[0] > 0:
                ex = np.clip(env[:, 1], 0, p0 - 1)
                ey = np.clip(env[:, 2], 0, p1 - 1)
                np.maximum.at(e_max, (ex, ey), env[:, 3].astype(np.float64) - g_env[ex, ey])
            env_band = e_max[band_cols]
            env_band = env_band[np.isfinite(env_band)]
            env_q90 = float(np.percentile(env_band, 90)) if env_band.size else 0.0
            polarity = +1 if con_q90 > env_q90 else -1
            print(
                f"[union] group polarity={'+1' if polarity > 0 else '-1'} "
                f"(concept top_dev q90={con_q90:.1f} vs env band e_max q90={env_q90:.1f}, "
                f"band cols={n_band})"
            )

    # ── 逐柱选供体；无供体 = 空洞如实保留 ────────────────────────────────────
    if select == "max_height" or polarity > 0:
        # 抬高型：柱顶/上偏离最高者（两口径逐柱排序一致，g_env 逐柱相同）。
        valid = np.isfinite(top_dev)  # [K,X,Y]：有保留体素（含 h=0 地面接触）
        score = np.where(valid, top_dev, -np.inf)
    else:
        # 下凹型：尾部杂柱（top_dev > 类内带内柱 q95）先剔除（长高杂柱在下凹
        # 类里是反向供体）；合格供体中取放置后柱面最低者（=最凹陷的水面/沟
        # 底）；整柱无合格供体 → 留空（环境保留，比反向生长合理）。
        pool = top_dev[np.isfinite(top_dev)]
        q95 = float(np.percentile(pool, 95)) if pool.size else np.inf
        valid = np.isfinite(top_dev) & (top_dev <= q95)
        score = np.where(valid, -top_dev, -np.inf)  # argmax = 最低柱面
        print(f"[union] polarity -1: top_dev q95={q95:.1f} (剔除尾部杂柱)")
    # DP / 桥接共用：柱级带掩膜 → 骨架路径
    paths = None
    bridge_vox = None
    if select == "dp" or int(bridge_max_span) > 0:
        wcol = np.zeros((p0, p1), dtype=np.float64)
        if env.shape[0] > 0:
            np.maximum.at(
                wcol,
                (np.clip(env[:, 1], 0, p0 - 1), np.clip(env[:, 2], 0, p1 - 1)),
                w_env,
            )
        paths = band_paths(wcol > float(band_thresh))

    if select == "dp":
        # 沿带骨架路径 Viterbi DP：emission 沿极性方向的高度偏好，
        # transition = 柱顶跳变 + 切换惩罚。候选集与 polarity 相同。
        # DP 得分按极性翻符号：+1 越高越好，−1 越低越好（valid 已剔除杂柱）。
        score_dp = np.where(polarity > 0, top_dev, -top_dev)
        chosen = np.full((p0, p1), -1, dtype=np.int64)
        for path in paths or []:
            assign = dp_donor_assign_path(
                path,
                score_dp,
                valid,
                height_weight=height_weight,
                jump_weight=jump_weight,
                switch_penalty=switch_penalty,
            )
            for (x, y), d in zip(path, assign):
                if d >= 0:
                    chosen[x, y] = int(d)
        # 骨架是带中心线（1 柱宽）。lateral_inherit=True 时带内未指派柱继承
        # 最近骨架柱的供体——实测（v9a 第一轮）会破坏横向并集覆盖（墙的宽度
        # 覆盖来自横向供体多样性，继承把骨架供体的无生长横向柱也钉死）→
        # 默认 False：骨架外柱一律回退逐柱 polarity 最优。
        from scipy.ndimage import distance_transform_edt

        assigned = chosen >= 0
        if bool(assigned.any()):
            need = (
                (wcol > float(band_thresh)) & (~assigned) & valid.any(axis=0)
                if lateral_inherit
                else np.zeros((p0, p1), dtype=bool)
            )
            if bool(need.any()):
                dist, inds = distance_transform_edt(~assigned, return_indices=True)
                xs, ys = np.nonzero(need)
                nn_d = chosen[inds[0][xs, ys], inds[1][xs, ys]]
                ok = valid[nn_d, xs, ys]
                chosen[xs[ok], ys[ok]] = nn_d[ok]
            # 回退：带外/肩带等未指派但有供体的柱，逐柱 polarity 最优
            # （DP 只管带内主干的相干性，w 缩放的羽化交给逐柱规则）。
            rest = (~(chosen >= 0)) & valid.any(axis=0)
            if bool(rest.any()):
                chosen[rest] = np.argmax(score, axis=0)[rest]
        has_con = chosen >= 0
        print(
            f"[union] dp assign: paths={len(paths or [])} served={int(has_con.sum())} "
            f"(gamma={switch_penalty} jump={jump_weight} height={height_weight})"
        )
    else:
        best_score = score.max(axis=0)
        has_con = np.isfinite(best_score)
        chosen = np.where(has_con, np.argmax(score, axis=0), -1).astype(np.int64)
    best_top = np.where(
        chosen[None] == np.arange(top_k.shape[0])[:, None, None],
        top_k, -np.inf,
    ).max(axis=0)  # 选中供体的放置后柱顶（供 fill）

    # ── 小空洞桥接（bridge_max_span > 0）：骨架路径插值 + 带宽内 EDT 扩展 ──
    if int(bridge_max_span) > 0 and paths is not None:
        from scipy.ndimage import distance_transform_edt

        placed = np.where(has_con, best_top, np.nan)  # 放置后柱面（供体）
        # (a) 骨架路径内：两侧最近已供柱线性插值
        bridged_cols: dict[tuple[int, int], float] = {}
        for path in paths:
            served = np.array([has_con[x, y] for x, y in path], dtype=bool)
            tops = np.array(
                [placed[x, y] if has_con[x, y] else np.nan for x, y in path]
            )
            bridged_cols.update(
                bridge_path_gaps(path, served, tops, max_span=int(bridge_max_span))
            )
        for (x, y), t in bridged_cols.items():
            has_con[x, y] = True
            placed[x, y] = t
        # (b) 带宽内非骨架柱的针孔：EDT 最近已供柱平推（距离 ≤ max_span）
        wcol2 = np.zeros((p0, p1), dtype=np.float64)
        if env.shape[0] > 0:
            np.maximum.at(
                wcol2,
                (np.clip(env[:, 1], 0, p0 - 1), np.clip(env[:, 2], 0, p1 - 1)),
                w_env,
            )
        band = wcol2 > float(band_thresh)
        hole = band & ~has_con
        if bool(hole.any()) and bool(has_con.any()):
            from scipy.ndimage import label as _label

            # 与路径段同口径的跨度限制：空洞连通块（8-连通，柱数）> max_span
            # 的整体留空（长空洞如实保留），只有小空洞/针孔进 EDT 平推。
            hlab, nhole = _label(hole, structure=np.ones((3, 3), dtype=int))
            if nhole:
                hsizes = np.bincount(hlab.ravel())
                big = hsizes > int(bridge_max_span)
                big[0] = False
                hole = hole & ~big[hlab]
            dist, inds = distance_transform_edt(~has_con, return_indices=True)
            fillable = hole & (dist <= float(bridge_max_span))
            xs, ys = np.nonzero(fillable)
            for x, y in zip(xs.tolist(), ys.tolist()):
                if (x, y) in bridged_cols:
                    continue
                t = placed[int(inds[0, x, y]), int(inds[1, x, y])]
                if np.isfinite(t):
                    bridged_cols[(x, y)] = float(t)
                    has_con[x, y] = True
                    placed[x, y] = float(t)
        for x, y in bridged_cols:
            chosen[x, y] = -2  # 桥接柱标记
        if bridged_cols:
            bx = np.array([c[0] for c in bridged_cols], dtype=np.int64)
            by = np.array([c[1] for c in bridged_cols], dtype=np.int64)
            lo = np.floor(g_env[bx, by]).astype(np.int64)
            hi = np.rint(np.array([bridged_cols[c] for c in zip(bx, by)])).astype(np.int64)
            hi = np.maximum(hi, lo)  # 柱面低于地面时只留地面一层
            cnt = np.maximum(hi - lo + 1, 0)
            total = int(cnt.sum())
            if total > 0:
                fx = np.repeat(bx, cnt)
                fy2 = np.repeat(by, cnt)
                starts = np.repeat(lo, cnt)
                offs = np.arange(total, dtype=np.int64) - np.repeat(
                    np.cumsum(cnt) - cnt, cnt
                )
                bridge_vox = np.stack(
                    [np.zeros(total, dtype=np.int64), fx, fy2, starts + offs],
                    axis=1,
                )
        print(
            f"[union] bridge: {len(bridged_cols)} cols bridged "
            f"(max_span={bridge_max_span})"
        )

    parts: list[np.ndarray] = []
    if bridge_vox is not None:
        parts.append(bridge_vox)
    # 环境规则（同 compose_geometry；概念无供体的柱不让位）
    if env.shape[0] > 0:
        ex = np.clip(env[:, 1], 0, p0 - 1)
        ey = np.clip(env[:, 2], 0, p1 - 1)
        e = env[:, 3].astype(np.float64) - g_env[ex, ey]
        e_max = np.full((p0, p1), -np.inf, dtype=np.float64)
        np.maximum.at(e_max, (ex, ey), e)
        em = np.maximum(e_max[ex, ey], 0.0)
        keep_env = (e <= 0.0) | (e <= (1.0 - w_env) * em) | (~has_con[ex, ey])
        parts.append(env[keep_env])
    # 选中供体的体素
    concept_vox: list[np.ndarray] = []
    if kept_parts:
        all_con = np.concatenate(kept_parts, axis=0)
        all_donor = np.concatenate(donor_of, axis=0)
        ccx = np.clip(all_con[:, 1], 0, p0 - 1)
        ccy = np.clip(all_con[:, 2], 0, p1 - 1)
        take = chosen[ccx, ccy] == all_donor
        if bool(take.any()):
            parts.append(all_con[take])
            concept_vox.append(all_con[take])
    # fill（同 compose_geometry：柱顶 > g_env 时实心填 [floor(g_env), top]）
    # 桥接柱已自带实心体素（bridge_vox），不走 fill。
    top_sel = np.where(
        has_con & (chosen >= 0) & (best_top > g_env), best_top, -np.inf
    )
    if fill and np.isfinite(top_sel).any():
        cols = np.argwhere(np.isfinite(top_sel))
        lo = np.floor(g_env[cols[:, 0], cols[:, 1]]).astype(np.int64)
        hi = top_sel[cols[:, 0], cols[:, 1]].astype(np.int64)
        lo = np.clip(lo, z_lo, z_hi)
        hi = np.clip(hi, z_lo, z_hi)
        cnt = np.maximum(hi - lo + 1, 0)
        total = int(cnt.sum())
        if total > 0:
            fx = np.repeat(cols[:, 0], cnt)
            fy = np.repeat(cols[:, 1], cnt)
            starts = np.repeat(lo, cnt)
            offs = np.arange(total, dtype=np.int64) - np.repeat(
                np.cumsum(cnt) - cnt, cnt
            )
            parts.append(
                np.stack(
                    [np.zeros(total, dtype=np.int64), fx, fy, starts + offs], axis=1
                )
            )
    if not parts:
        if return_prov:
            return (
                np.zeros((0, 4), dtype=np.int64),
                chosen,
                np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8),
            )
        return np.zeros((0, 4), dtype=np.int64), chosen
    out = np.concatenate(parts, axis=0)
    out[:, 1] = np.clip(out[:, 1], 0, p0 - 1)
    out[:, 2] = np.clip(out[:, 2], 0, p1 - 1)
    out[:, 3] = np.clip(out[:, 3], z_lo, z_hi)
    key = (out[:, 1] * p1 + out[:, 2]) * (z_hi - z_lo + 1) + (out[:, 3] - z_lo)
    uniq = np.unique(key)
    res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
    res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
    res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
    res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
    if return_prov:
        prov = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
        for cp in concept_vox + ([bridge_vox] if bridge_vox is not None else []):
            if cp is not None and cp.shape[0]:
                prov[cp[:, 1], cp[:, 2], cp[:, 3] - z_lo] = 1
        # fill 体素 = 概念支撑（top_sel 的实心填充段）；但环境地壳
        # （z ≤ floor(g_env)，e≤0 段）保持环境来源——柱内下段基座与上段
        # 概念生长在 provenance 上严格分开。
        if fill and np.isfinite(top_sel).any():
            fcols = np.argwhere(np.isfinite(top_sel))
            for x, y in fcols:
                lo = max(int(np.floor(g_env[x, y])) + 1, z_lo)
                hi = min(int(top_sel[x, y]), z_hi)
                if hi >= lo:
                    prov[x, y, lo - z_lo : hi - z_lo + 1] = 1
        return res, chosen, prov
    return res, chosen


# ── 沿骨架路径的供体指派（DP）与小空洞桥接 ──────────────────────────────────

_NEI8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def band_paths(band_mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """带掩膜骨架化后拆成节点间路径（列坐标序列，8-连通）。

    节点 = 度 ≠ 2 的骨架像素（端点度 1、分叉度 ≥3）；路径 = 节点间的度-2
    链；纯环（全度 2）任取一点走完。交叉口列会属于多条路径（调用方按路径
    顺序后者覆盖前者——已记录的近似，交界柱的供体指派不做全局一致）。
    """
    from scipy.ndimage import convolve
    from skimage.morphology import skeletonize

    band_mask = np.asarray(band_mask, dtype=bool)
    skel = skeletonize(band_mask)
    if not bool(skel.any()):
        return []
    deg = (
        convolve(skel.astype(np.int32), np.ones((3, 3), dtype=np.int32), mode="constant")
        - skel.astype(np.int32)
    )
    pts = set(map(tuple, np.argwhere(skel).tolist()))
    nodes = {p for p in pts if int(deg[p]) != 2}

    def _neigh(p):
        return [
            (p[0] + dx, p[1] + dy) for dx, dy in _NEI8 if (p[0] + dx, p[1] + dy) in pts
        ]

    seen: set[tuple] = set()
    paths: list[list[tuple[int, int]]] = []

    def _walk(a, b):
        path = [a, b]
        seen.add((a, b))
        seen.add((b, a))
        cur = b
        while cur not in nodes:
            nxts = [q for q in _neigh(cur) if (cur, q) not in seen]
            if not nxts:
                break
            nxt = nxts[0]
            seen.add((cur, nxt))
            seen.add((nxt, cur))
            path.append(nxt)
            cur = nxt
        return path

    for n in nodes:
        for nb in _neigh(n):
            if (n, nb) not in seen:
                paths.append(_walk(n, nb))
    # 纯环（无节点的残留边）
    for p in list(pts):
        for nb in _neigh(p):
            if (p, nb) not in seen:
                paths.append(_walk(p, nb))
    return paths


def dp_donor_assign_path(
    path: list[tuple[int, int]],
    top_dev: np.ndarray,
    valid: np.ndarray,
    *,
    height_weight: float = 0.3,
    jump_weight: float = 0.5,
    switch_penalty: float = 3.0,
) -> np.ndarray:
    """单条骨架路径上的供体指派 Viterbi DP。

    目标（纯几何、无类特例）：
        Σ_i −height_weight·top_dev[d_i]（沿极性方向的高度偏好；调用方已把
        top_dev 按极性翻好符号）+ Σ jump_weight·|top_i − top_{i−1}|
        + switch_penalty·[d_i ≠ d_{i−1}]
    约束：每柱只能选该柱 ``valid`` 的供体；无 valid 供体的柱保持 −1
    （把路径拆成可行段分别 DP）。

    Returns:
        ``[L]`` int64 供体序号（-1 = 无供体留空）。
    """
    K = int(top_dev.shape[0])
    L = len(path)
    out = np.full(L, -1, dtype=np.int64)
    INF = 1e18

    def _tops(i):
        x, y = path[i]
        return top_dev[:, x, y], valid[:, x, y]

    i = 0
    while i < L:
        _, v = _tops(i)
        if not bool(v.any()):
            i += 1
            continue
        j = i
        while j + 1 < L and bool(_tops(j + 1)[1].any()):
            j += 1
        # DP over path[i..j]
        n = j - i + 1
        V = np.full((n, K), INF)
        ptr = np.full((n, K), -1, dtype=np.int64)
        t0, v0 = _tops(i)
        V[0] = np.where(v0, -height_weight * t0, INF)
        for k in range(1, n):
            tk, vk = _tops(i + k)
            tp, _ = _tops(i + k - 1)
            tp_ok = np.isfinite(tp)
            tp_c = np.where(tp_ok, tp, 0.0)
            for b in range(K):
                if not vk[b]:
                    continue
                trans = (
                    V[k - 1]
                    + np.where(tp_ok, jump_weight * np.abs(tp_c - tk[b]), 0.0)
                    + np.where(np.arange(K) == b, 0.0, switch_penalty)
                )
                a = int(np.argmin(trans))
                V[k, b] = trans[a] - height_weight * tk[b]
                ptr[k, b] = a
        b = int(np.argmin(V[n - 1]))
        for k in range(n - 1, -1, -1):
            out[i + k] = b
            b = int(ptr[k, b]) if k > 0 else -1
        i = j + 1
    return out


def bridge_path_gaps(
    path: list[tuple[int, int]],
    served: np.ndarray,
    placed_top: np.ndarray,
    *,
    max_span: int = 8,
) -> dict[tuple[int, int], float]:
    """路径上无供体柱的小空洞桥接：两侧最近已供柱的柱顶按路径距离线性插值。

    空洞段长度 ≤ ``max_span`` 才桥接，超出如实留空；路径端点侧的悬空段用
    单侧柱顶平推。纯几何闭运算，对抬高/下凹同一语义（插值的是放置后柱
    面，极性无关）。返回 ``{列: 柱顶}``。
    """
    L = len(path)
    served = np.asarray(served, dtype=bool)
    placed_top = np.asarray(placed_top, dtype=np.float64)
    out: dict[tuple[int, int], float] = {}
    i = 0
    while i < L:
        if served[i]:
            i += 1
            continue
        j = i
        while j + 1 < L and not served[j + 1]:
            j += 1
        run = j - i + 1
        if run <= int(max_span):
            t0 = placed_top[i - 1] if i > 0 and served[i - 1] else None
            t1 = placed_top[j + 1] if j + 1 < L and served[j + 1] else None
            for k in range(i, j + 1):
                if t0 is not None and t1 is not None:
                    t = t0 + (t1 - t0) * (k - i + 1) / (run + 1)
                elif t0 is not None:
                    t = t0
                elif t1 is not None:
                    t = t1
                else:
                    continue
                out[path[k]] = float(t)
        i = j + 1
    return out


def provenance_point_weights(
    prov_cls: np.ndarray,
    coords,
    n_classes: int,
    *,
    dilate: int = 0,
    dilate_weight: float = 0.5,
) -> np.ndarray:
    """逐体素概念权重 ``[N, F]``（SLAT provenance 条件）。

    ``prov_cls`` ``[X,Y,Z]`` int8：复合输出的逐体素类归属（≥0 = 该类概念
    供体/fill/桥接，−1 = 环境）。``coords`` 与之一一对应（``[N,4]``）。
    概念体素权重 1、环境 0；``dilate`` > 0 时核心外扩 N 体素的壳层
    （只扩进环境体素）取 ``dilate_weight``——边界软硬可调，默认 0 = 硬边界。
    """
    from scipy.ndimage import binary_dilation

    prov = np.asarray(prov_cls)
    if prov.ndim != 3:
        raise ValueError(f"prov_cls shape {prov.shape} expected [X,Y,Z]")
    arr = _as_np4(coords)
    F = int(n_classes)
    if F < 1:
        raise ValueError("n_classes must be >= 1")
    if dilate < 0:
        raise ValueError("dilate must be >= 0")
    if not (0.0 <= dilate_weight <= 1.0):
        raise ValueError("dilate_weight must be in [0, 1]")
    wvol = np.zeros((*prov.shape, F), dtype=np.float32)
    for fi in range(F):
        core = prov == fi
        wvol[..., fi][core] = 1.0
        if dilate > 0 and bool(core.any()):
            shell = binary_dilation(core, iterations=int(dilate)) & (prov < 0)
            wvol[..., fi][shell] = float(dilate_weight)
    x = np.clip(arr[:, 1], 0, prov.shape[0] - 1)
    y = np.clip(arr[:, 2], 0, prov.shape[1] - 1)
    z = np.clip(arr[:, 3], 0, prov.shape[2] - 1)
    return wvol[x, y, z]


def provenance_shell_volume(
    prov_cls: np.ndarray,
    fi_list,
    dilate: int,
) -> np.ndarray:
    """指定类集合的 provenance 壳层体素掩码 ``[X,Y,Z]`` bool。

    壳层 = 这些类核心的 ``dilate`` 圈 city-block 膨胀 ∩ 环境体素
    （``prov < 0``），与 ``provenance_point_weights`` 的壳层口径一致。
    用途：oneway Pass B 三向分派——下凹型（polarity<0）概念的壳层用
    **环境 cond** 重染（岸唇是"本地地形"，只是恰在水边），而非概念 cond。
    """
    from scipy.ndimage import binary_dilation

    prov = np.asarray(prov_cls)
    if dilate < 1:
        raise ValueError("dilate must be >= 1 for a shell to exist")
    core = np.zeros(prov.shape, dtype=bool)
    for fi in fi_list:
        core |= prov == int(fi)
    if not bool(core.any()):
        return np.zeros(prov.shape, dtype=bool)
    return binary_dilation(core, iterations=int(dilate)) & (prov < 0)


def band_slab_occupancy(
    planar_w: np.ndarray,
    *,
    z_lo: int = 26,
    z_hi: int = 30,
    band_thresh: float = 0.5,
    z_size: int = 64,
) -> np.ndarray:
    """带形薄板占用（SDEdit 基底）：``w > band_thresh`` 的柱在
    ``z ∈ [z_lo, z_hi)`` 置占用。纯地图函数，无类特例。

    Returns:
        bool ``[X, Y, z_size]``，只标记 [z_lo, z_hi) 区间。
    """
    pw = np.asarray(planar_w, dtype=np.float64)
    band = pw > float(band_thresh)
    occ = np.zeros((*pw.shape, int(z_size)), dtype=bool)
    occ[:, :, int(z_lo) : int(z_hi)] = band[:, :, None]
    return occ


def sdedit_blend(z_init, noise, t_start: float):
    """SDEdit 半噪声初始点：``z = (1−t)·z_init + t·ε``（rectified flow 约定）。

    t=0 → 纯 z_init（无噪声，等于不重生成）；t=1 → 纯噪声（等于无先验）。
    """
    t = float(t_start)
    if not (0.0 <= t <= 1.0):
        raise ValueError("t_start must be in [0, 1]")
    return (1.0 - t) * z_init + t * noise


# ── auto 通道分派（用户裁决：所有概念类统一走管线，通道由测量自动分派） ──────

# 管线常量（文档化的判决规则，不是配置旋钮、不是类分支）：
# 带内柱顶偏离（top_dev = 柱顶 − 供体自身 p15 地面）的 p90 低于此值（体素）
# → 贴地概念（几何偏离可忽略）→ 外观通道。
CHANNEL_FLAT_DEV_P90 = 2.0


def measure_donor_deviation(
    donor_coords_list,
    w_map: np.ndarray,
    env_coords,
    *,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    exclude_z: tuple[int, int] | None = None,
) -> dict:
    """供体群带内偏离统计（auto 通道分派的测量，与 compose 同口径同参数）。

    带内 = ``w_map > W_EPS``。逐供体逐柱：``top_dev = max z − g_con(col)``、
    ``bot_dev = min z − g_con(col)``；环境在同批柱上的 ``e_max``。
    极性 = 概念 top_dev 的 q90 是否超过环境 e_max 的 q90（尾部口径，
    与 compose_geometry_union 的群体极性同一规则）。
    """
    wm = np.asarray(w_map, dtype=np.float64)
    p0, p1 = wm.shape
    band = wm > W_EPS
    g_env = estimate_ground_map(
        env_coords, (p0, p1), ground_pct=ground_pct, smooth_k=smooth_k
    )
    e_max = np.full((p0, p1), -np.inf, dtype=np.float64)
    env = _as_np4(env_coords)
    if env.shape[0] > 0:
        np.maximum.at(
            e_max,
            (np.clip(env[:, 1], 0, p0 - 1), np.clip(env[:, 2], 0, p1 - 1)),
            env[:, 3].astype(np.float64) - g_env[
                np.clip(env[:, 1], 0, p0 - 1), np.clip(env[:, 2], 0, p1 - 1)
            ],
        )
    env_band = e_max[band]
    env_band = env_band[np.isfinite(env_band)]
    env_q90 = float(np.percentile(env_band, 90)) if env_band.size else 0.0

    tops, bots = [], []
    for cd in donor_coords_list:
        con = _as_np4(cd)
        if con.shape[0] == 0:
            continue
        g_con = estimate_ground_map(
            con, (p0, p1), ground_pct=ground_pct, smooth_k=smooth_k
        )
        cx = np.clip(con[:, 1], 0, p0 - 1)
        cy = np.clip(con[:, 2], 0, p1 - 1)
        inb = band[cx, cy]
        if exclude_z is not None:
            # 通用规则：测量应度量概念自身几何，剔除注入先验（RePaint 占板）
            # 所在 z 区间的体素。区间是管线已知参数（repaint.thick）。
            inb = inb & ~((con[:, 3] >= exclude_z[0]) & (con[:, 3] < exclude_z[1]))
        if not bool(inb.any()):
            continue
        h = con[inb, 3].astype(np.float64) - g_con[cx[inb], cy[inb]]
        key = cx[inb] * p1 + cy[inb]
        hd = np.full(p0 * p1, -np.inf)
        hb = np.full(p0 * p1, np.inf)
        np.maximum.at(hd, key, h)
        np.minimum.at(hb, key, h)
        tops.append(hd[np.isfinite(hd)])
        bots.append(hb[np.isfinite(hb)])
    tops = np.concatenate(tops) if tops else np.array([0.0])
    bots = np.concatenate(bots) if bots else np.array([0.0])
    con_q90 = float(np.percentile(tops, 90))
    return {
        "top_dev_p50": float(np.percentile(tops, 50)),
        "top_dev_p90": float(np.percentile(tops, 90)),
        "top_dev_max": float(tops.max()),
        "bot_dev_p10": float(np.percentile(bots, 10)),
        "bot_dev_min": float(bots.min()),
        "con_q90": con_q90,
        "env_q90": env_q90,
        "polarity": +1 if con_q90 > env_q90 else -1,
        "n_band_cols": int(band.sum()),
        "n_donor_cols": int(tops.size),
    }


def dispatch_concept_channel(stats: dict) -> str:
    """auto 分派规则（管线常量判决，非类分支）：

    - ``top_dev_p90 < CHANNEL_FLAT_DEV_P90``（贴地型，几何偏离可忽略）
      → ``appearance``；
    - 极性 +1（抬高型）→ ``assemble``（形态库可收割）；
    - 极性 −1（下凹型）→ ``union``（+polarity 选择）。
    """
    if float(stats["top_dev_p90"]) < CHANNEL_FLAT_DEV_P90:
        return "appearance"
    return "assemble" if int(stats["polarity"]) > 0 else "union"


def clear_band_columns(
    coords,
    w,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    ground_keep: int = 2,
    clear_thresh: float = 0.5,
) -> np.ndarray:
    """贴地概念的外观通道几何：带芯环境柱清出地面以上（留薄板防穿底）。

    与 ``compose_geometry`` 的环境让位同族（"概念高度=0"的零高度特例）：
    - ``e = z − g(col) ≤ 0``（地壳）必保留；
    - 带芯（``w ≥ clear_thresh``）额外保留 ``e < ground_keep`` 的地面薄板；
    - 其余 ``e > 0`` 保留 iff ``e ≤ (1−w)·e_max(col)``——肩带按 w 渐缩，
      带外（w=0）原样全留。

    只依赖地图带场与地面估计，无类特例。
    """
    arr = _as_np4(coords)
    w = _check_w(w, arr.shape[0], "w")
    if ground_keep < 1:
        raise ValueError("ground_keep must be >= 1")
    if not (0.0 < clear_thresh <= 1.0):
        raise ValueError("clear_thresh must be in (0, 1]")
    if arr.shape[0] == 0:
        return arr
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    g = estimate_ground_map(arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k)
    x = np.clip(arr[:, 1], 0, p0 - 1)
    y = np.clip(arr[:, 2], 0, p1 - 1)
    e = arr[:, 3].astype(np.float64) - g[x, y]
    e_max = np.full((p0, p1), -np.inf, dtype=np.float64)
    np.maximum.at(e_max, (x, y), e)
    em = np.maximum(e_max[x, y], 0.0)
    keep = (e <= (1.0 - w) * em) | ((w >= float(clear_thresh)) & (e < float(ground_keep)))
    return arr[keep]


def paste_donor_plate(
    coords,
    donor_coords_list,
    donor_ws,
    *,
    grid_shape: tuple[int, int],
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    plate_h: int = 2,
    w_thresh: float = W_EPS,
    z_lo: int = 0,
    z_hi: int = 63,
) -> tuple[np.ndarray, np.ndarray]:
    """贴地概念的外观通道：清理后贴上**供体世界的地面薄板**（替换外观承诺弱
    的露出地壳——地壳是环境来源、从未当表面生成过）。

    每个带内柱：收集全体供体柱内 ``h ∈ [0, plate_h)``（各自 p15 地面以上）
    的体素，并集放到 ``g_env(col)`` 起。返回 ``(coords, prov_add)``：
    prov_add 为 ``[X,Y,Z]`` int8（1 = 供体板 = 概念来源），供 SLAT
    provenance 全承诺上色。纯几何、无类分支。
    """
    arr = _as_np4(coords)
    p0, p1 = int(grid_shape[0]), int(grid_shape[1])
    g_env = estimate_ground_map(arr, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k)
    plate_vox: dict[tuple[int, int], set[int]] = {}
    for cd, wd in zip(donor_coords_list, donor_ws):
        con = _as_np4(cd)
        w = _check_w(wd, con.shape[0], "donor_w")
        if con.shape[0] == 0:
            continue
        g_con = estimate_ground_map(con, grid_shape, ground_pct=ground_pct, smooth_k=smooth_k)
        cx = np.clip(con[:, 1], 0, p0 - 1)
        cy = np.clip(con[:, 2], 0, p1 - 1)
        h = con[:, 3].astype(np.float64) - g_con[cx, cy]
        sel = (w > float(w_thresh)) & (h >= 0.0) & (h < float(plate_h))
        if not bool(sel.any()):
            continue
        z_new = np.clip(np.rint(g_env[cx[sel], cy[sel]] + h[sel]), z_lo, z_hi).astype(np.int64)
        for (x, y), z in zip(zip(cx[sel].tolist(), cy[sel].tolist()), z_new.tolist()):
            plate_vox.setdefault((x, y), set()).add(z)
    if not plate_vox:
        return arr, np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
    add = np.array(
        [(0, x, y, z) for (x, y), zs in plate_vox.items() for z in sorted(zs)],
        dtype=np.int64,
    )
    prov = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
    prov[add[:, 1], add[:, 2], add[:, 3] - z_lo] = 1
    out = np.concatenate([arr, add], axis=0)
    key = (out[:, 1] * p1 + out[:, 2]) * (z_hi - z_lo + 1) + (out[:, 3] - z_lo)
    uniq = np.unique(key)
    res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
    res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
    res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
    res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
    return res, prov


def repaint_known(z, z_init, eps_known, mask, t: float):
    """RePaint 式硬约束（rectified-flow 版）：带区覆盖为基底前向加噪态。

    ``z_known(t) = (1−t)·z_init + t·ε_known``（ε_known 采样开始抽一次）；
    掩码外不动。t=1 → ε_known（全噪声起步），t=0 → z_init（终局=基底）。
    """
    t = float(t)
    if not (0.0 <= t <= 1.0):
        raise ValueError("t must be in [0, 1]")
    known = (1.0 - t) * z_init + t * eps_known
    import torch

    if torch.is_tensor(z):
        m = mask.to(dtype=torch.bool)
        while m.ndim < z.ndim:
            m = m[..., None]  # 广播到 z 的维数（如 [N] → [N,1] 对 [N,C]）
        return torch.where(m, known.to(z.dtype), z)
    return np.where(mask, known, z)


def close_skeleton_gaps(
    coords,
    w_map: np.ndarray,
    served: np.ndarray,
    *,
    band_thresh: float = 0.5,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    fill_mode: str = "top",
    plate_h: int = 2,
    max_span: int = 8,
    hard_cap: int = 64,
    z_lo: int = 0,
    z_hi: int = 63,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """骨架残余段闭合（几何复合后的通用后处理）。

    沿带骨架路径找**未达标柱列 run**（``served`` 由调用方按通道语义给出：
    抬高型=生长达标，贴地型=有概念板，下凹型=有下凹水面），按两侧最近达标
    柱的实测柱顶线性插值逐柱填补；``fill_mode="top"`` 从地面填到插值柱顶
    （抬高型），``"plate"`` 只填 ``[g, g+plate_h)`` 薄板（贴地型）。跨度自
    适应：从 ``max_span`` 起翻倍直到骨架全覆盖或达 ``hard_cap``。带内非骨
    架柱用 EDT 最近达标柱平推（同一跨度上限）。

    只依赖带骨架 + 实测统计量，无类分支。返回 ``(coords, prov_add, stats)``：
    prov_add [X,Y,Z] int8（1 = 填补体素 = 概念来源）。
    """
    from scipy.ndimage import distance_transform_edt

    if fill_mode not in ("top", "plate"):
        raise ValueError(f"fill_mode must be top|plate, got {fill_mode!r}")
    arr = _as_np4(coords)
    wm = np.asarray(w_map, dtype=np.float64)
    p0, p1 = wm.shape
    served = np.asarray(served, dtype=bool)
    if served.shape != (p0, p1):
        raise ValueError(f"served shape {served.shape} != {(p0, p1)}")
    band = wm > float(band_thresh)

    g = estimate_ground_map(arr, (p0, p1), ground_pct=ground_pct, smooth_k=smooth_k)
    top = np.full((p0, p1), np.nan, dtype=np.float64)
    if arr.shape[0] > 0:
        np.fmax.at(
            top,
            (np.clip(arr[:, 1], 0, p0 - 1), np.clip(arr[:, 2], 0, p1 - 1)),
            arr[:, 3].astype(np.float64),
        )

    open_mask = band & ~served
    if not bool(open_mask.any()):
        return arr, np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8), {
            "n_filled_cols": 0, "final_span": 0,
        }

    paths = band_paths(band)
    filled: dict[tuple[int, int], float] = {}
    span = int(max_span)
    while bool(open_mask.any()) and span <= int(hard_cap):
        tops_work = top.copy()
        for col, t in filled.items():
            tops_work[col] = t
        new = 0
        for path in paths:
            srv = np.array(
                [bool(served[x, y]) or (x, y) in filled for x, y in path],
                dtype=bool,
            )
            tps = np.array([tops_work[x, y] for x, y in path], dtype=np.float64)
            need = np.array([bool(open_mask[x, y]) for x, y in path])
            got = bridge_path_gaps(path, srv & ~need, tps, max_span=span)
            for col, t in got.items():
                if open_mask[col] and np.isfinite(t):
                    filled[col] = t
                    open_mask[col] = False
                    tops_work[col] = t
                    new += 1
        span *= 2
    # 带内非骨架柱：EDT 平推最近已达标/已填补柱
    still = open_mask
    if bool(still.any()):
        ref = served.copy()
        for col in filled:
            ref[col] = True
        dist, inds = distance_transform_edt(~ref, return_indices=True)
        xs, ys = np.nonzero(still)
        for x, y in zip(xs.tolist(), ys.tolist()):
            if dist[x, y] <= float(hard_cap):
                t = tops_work[int(inds[0, x, y]), int(inds[1, x, y])]
                if np.isfinite(t):
                    filled[(x, y)] = float(t)

    prov_add = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
    add = []
    for (x, y), t in filled.items():
        gg = g[x, y]
        if fill_mode == "top":
            tt = float(t) if np.isfinite(t) else float(np.floor(gg))
            tt = max(tt, float(np.floor(gg) + 1.0))
            lo, hi = int(np.floor(gg)), int(round(tt))
        else:
            lo = int(np.floor(gg))
            hi = min(lo + int(plate_h) - 1, z_hi)
        hi = min(hi, z_hi)
        for z in range(max(lo, z_lo), hi + 1):
            add.append((0, x, y, z))
    if add:
        a = np.asarray(add, dtype=np.int64)
        prov_add[a[:, 1], a[:, 2], a[:, 3] - z_lo] = 1
        arr = np.concatenate([arr, a], axis=0)
        key = (arr[:, 1] * p1 + arr[:, 2]) * (z_hi - z_lo + 1) + (arr[:, 3] - z_lo)
        uniq = np.unique(key)
        res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
        res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
        res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
        res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
        arr = res
    stats = {"n_filled_cols": len(filled), "final_span": span}
    return arr, prov_add, stats


# ── 构造连续曲面通道（union/appearance 几何步骤的统一替代） ──────────────────


def cone_envelope(seed: np.ndarray, lam: float, *, max_iter: int = 64) -> np.ndarray:
    """锥形下包络（city-block）：``S(p) = min_q seed(q) + lam·d4(p,q)``。

    沿两轴交替做精确 1-D 包络（running-min 技巧）迭代到不动点。不动点满足
    任意 4 邻域 ``|S(p) − S(nb)| ≤ lam``——即坡度上界 λ 的 Lipschitz 保证。
    ``seed`` 中 +inf 表示无约束。
    """
    if lam <= 0:
        raise ValueError("lam must be > 0")
    S = np.asarray(seed, dtype=np.float64).copy()
    a0 = np.arange(S.shape[0], dtype=np.float64)[:, None] * float(lam)
    a1 = np.arange(S.shape[1], dtype=np.float64)[None, :] * float(lam)
    for _ in range(int(max_iter)):
        prev = S
        for arr, ax in ((a0, 0), (a1, 1)):
            lo = np.minimum.accumulate(S - arr, axis=ax) + arr
            hi = np.flip(
                np.minimum.accumulate(np.flip(S + arr, axis=ax), axis=ax), axis=ax
            ) - arr
            S = np.minimum(S, np.minimum(lo, hi))
        if np.array_equal(S, prev):
            break
    return S


def _fill_nan_nearest(g: np.ndarray) -> np.ndarray:
    """NaN 柱（无环境体素）用最近有效柱填补——调和求解需要全场边界值。"""
    from scipy.ndimage import distance_transform_edt

    g = np.asarray(g, dtype=np.float64)
    valid = ~np.isnan(g)
    if bool(valid.all()):
        return g
    if not bool(valid.any()):
        return np.zeros_like(g)
    inds = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return g[inds[0], inds[1]]


def _harmonic_base_surface(
    g: np.ndarray, band: np.ndarray, *, anchor: float = 0.0, lam: float = 1.0
) -> np.ndarray:
    """基准曲面 B 的调和求解：带内解 ΔB=0（anchor=0），带外 Dirichlet B=g。

    调和函数是 Dirichlet 能量 ``Σ|∇B|²`` 的唯一最小化子——在「贴合带外
    环境地面」约束下能达到的最光滑曲面，且满足**最大值原理**（带内值严格
    夹在边界值之间，构造上无过冲/隆起）。交叉口无需多路径均值：调和方程
    在任意拓扑的带域上整体求解，汇合/分叉自然协调。``anchor>0`` 退化为
    screened Poisson（``anchor·Σ(B−g)² + λ·Σ|∇B|²``），带内向环境地面回拉，
    平滑尺度 ≈ sqrt(λ/anchor)。

    地图边缘为**零通量 Neumann**（缺失邻居不进对角线）——否则等价于在图
    界钉 B=0，触及图界的带会向 0 下垂。anchor=0 时若某个带连通分量没有
    任何带外邻居（纯 Neumann 分量，仅当带覆盖全图才可能出现），拉氏矩阵
    有常数零空间 → 将该分量首柱钉到 gf（单点 Dirichlet）使系统可解。
    """
    from scipy.ndimage import label as cc_label
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import factorized

    p0, p1 = g.shape
    gf = _fill_nan_nearest(g)
    band = np.asarray(band, dtype=bool)
    if not bool(band.any()):
        return gf
    pts = np.argwhere(band)
    pid = -np.ones((p0, p1), dtype=np.int64)
    pid[band] = np.arange(len(pts))

    # anchor=0 奇异性守卫：无带外邻居的纯 Neumann 分量各钉一根柱到 gf
    pinned = np.zeros(len(pts), dtype=bool)
    if anchor == 0.0:
        from scipy.ndimage import binary_dilation

        comp, ncomp = cc_label(band)
        for c in range(1, ncomp + 1):
            in_comp = comp == c
            if not bool((binary_dilation(in_comp) & ~band).any()):
                first = np.argwhere(in_comp)[0]
                pinned[pid[first[0], first[1]]] = True

    rows, cols, vals = [], [], []
    rhs = np.zeros(len(pts), dtype=np.float64)
    for k, (x, y) in enumerate(pts):
        if pinned[k]:
            rows.append(k); cols.append(k); vals.append(1.0)
            rhs[k] = gf[x, y]
            continue
        diag = float(anchor)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < p0 and 0 <= ny < p1):
                continue  # 图界零通量 Neumann：缺失邻居不进对角线
            diag += lam
            if band[nx, ny] and not pinned[pid[nx, ny]]:
                rows.append(k); cols.append(pid[nx, ny]); vals.append(-lam)
            elif band[nx, ny]:
                rhs[k] += lam * gf[nx, ny]  # 钉住邻居 = Dirichlet gf
            else:
                rhs[k] += lam * gf[nx, ny]  # 带外 Dirichlet 边界贡献
        rows.append(k); cols.append(k); vals.append(diag)
        rhs[k] += float(anchor) * gf[x, y]
    A = coo_matrix((vals, (rows, cols)), shape=(len(pts), len(pts))).tocsc()
    try:
        sol = factorized(A)(rhs)
    except Exception:
        return gf
    if not bool(np.isfinite(sol).all()):
        return gf
    B = gf.copy()
    B[band] = sol
    return B


def _smooth_base_surface(
    g: np.ndarray, paths, band: np.ndarray, *, smooth_win: int = 9
) -> np.ndarray:
    """基准曲面 B：环境地面 g 沿带骨架路径 1-D 平滑；交叉口多路径覆盖取均值；
    带内非骨架柱 EDT 最近骨架柱平推。"""
    from scipy.ndimage import distance_transform_edt, uniform_filter1d

    p0, p1 = g.shape
    acc = np.zeros((p0, p1), dtype=np.float64)
    cnt = np.zeros((p0, p1), dtype=np.int64)
    for path in paths:
        if len(path) < 2:
            continue
        v = np.array([g[x, y] for x, y in path], dtype=np.float64)
        vs = uniform_filter1d(v, size=int(smooth_win), mode="nearest")
        for (x, y), vv in zip(path, vs):
            acc[x, y] += vv
            cnt[x, y] += 1
    B = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    known = cnt > 0
    need = band & ~known
    if bool(need.any()) and bool(known.any()):
        _, inds = distance_transform_edt(~known, return_indices=True)
        B[need] = B[inds[0][need], inds[1][need]]
    return np.where(np.isnan(B), g, B)  # 带外回落 g（不使用）


def compose_surface_channel(
    env_coords,
    w_map: np.ndarray,
    *,
    polarity: int,
    depth_stats: dict | None = None,
    ground_pct: float = 15.0,
    smooth_k: int = 5,
    clear_thresh: float = 0.5,
    max_dig: float = 4.0,
    plate_h: int = 2,
    smooth_win: int = 9,
    band_thresh: float = 0.5,
    z_lo: int = 0,
    z_hi: int = 63,
    slope_cut: bool = False,
    slope_lambda: float = 1.0,
    bank_h: float = 0.0,
    base_surface: str = "smooth",
    base_anchor: float = 0.0,
    seam_cut: bool = False,
    seam_kappa: float = 16.0,
    seam_delete_w: float = 0.1,
    seam_wmin: float = 0.05,
    fill_down: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """构造连续曲面通道：union（下凹）与 appearance（贴地）的几何步骤统一替代。

    逐柱离散供体选择连续性先天无保证（台阶/断点），改为：基准曲面 B =
    环境地面沿带骨架平滑（交叉口取均值、非骨架柱 EDT 平推）；概念表面 =
    B + 极性方向偏移（供体实测统计定幅度）；带芯真替换（清 S 以上环境体
    素）、肩部按 (1−w) 渐缩切割；下凹型实心填水柱 [槽底, 水面]、贴地型贴
    [S, S+plate_h) 薄板。连续性由曲面平滑构造保证（无需事后桥接）。

    贴地型（polarity ≥ 0）的切割与薄板放置只作用于带芯 ``w ≥ clear_thresh``
    （与 ``clear_band_columns`` / ``paste_donor_plate`` 同口径）：肩带
    （w < clear_thresh）环境逐位保留——否则薄板覆盖肩带会把路面摊宽
    （road 板覆肩带偏宽的修复），而未铺板的肩带被切割又会露出从未当过
    表面的地壳（外观承诺弱）。下凹型（polarity < 0）保留 W_EPS 放置与
    (1−w) 渐缩切割—— tapered 岸坡是河道的设计形态。

    下凹型的 ``bank_h > 0``（岸沿齐平/楔形充水）：切割面暴露高度
    ``cut − surf = (1−w)(top−g)`` 在高柱（树/建筑）处可达 10+ 体素——
    覆盖率实测（2026-10-10）证明这类"从未当过表面的地壳"在解码器下
    **弱发射**（高斯小且透明、顶视覆盖率≈0、渲染为背景白），且 cond 重染
    两轮证伪（白是发射缺失不是颜色）。``bank_h`` 把每柱切割线上限压到
    ``min(cut, surf + bank_h)``、水柱实心填到该线——高柱只露出 ≤ bank_h
    的浅水 stump（树干基部淹水，自然河漫滩形态），暴露地壳被强发射的
    水体素覆盖（水面覆盖率≈1.0 实测）。平地 face=0 时行为不变。

    ``slope_cut``（仅 polarity<0 生效）：把肩部线性 w 羽化切割换成
    **Lipschitz 坡度受限切割**——以带芯（w>band_thresh）概念面 B−δ 为种子，
    ``S_cut(p) = min(top_col(p), min_q∈带芯 [(B−δ)(q) + λ·d4(p,q)])``，
    带芯内仍精确切到放置面 S−wδ，区外以坡度 λ 爬升直到与原始地形相交。
    垂直悬崖在构造上消失（demo4_river 白边主因：岸壁/截面地壳从未当过
    表面、外观承诺弱）；平底处创面反而比线性切割更窄（包络 ~1 柱即落地），
    高柱（树/建筑）截成向水面递降的缓坡而非垂直断桩。λ 与 δ 的关系：
    主岸坡宽 ≈ δ/λ。λ 是管线常量（默认 1.0 = 45°），不是类旋钮。

    Args:
        polarity: −1 下凹 / +1 抬高或贴地（抬高型不走本通道，此处贴地）。
        depth_stats: 供体实测统计（``bot_dev_p10`` 等）；缺省时 δ=1、槽厚=δ。
        base_surface: 基准曲面构造——``"smooth"``（骨架 1-D 平滑 + EDT 平推，
            默认）或 ``"harmonic"``（带内解 ΔB=0、带外 Dirichlet B=g 的整体
            调和求解；Dirichlet 能量最小化子，最大值原理防过冲，交叉口无需
            多路径均值）。
        base_anchor: harmonic 档的带内回拉强度（screened Poisson 的 anchor；
            0 = 纯调和）。
        seam_cut: 下凹型肩带的图割复合（方向 A）：逐柱二元归属写成
            submodular 能量、max-flow 全局最优——缝沿「地面≈概念面」等高线
            走（自然岸线）并绕开高柱，构造性消除 (1−w) 渐缩的暴露地壳带。
            与 slope_cut 互斥。贴地型（polarity ≥ 0）暂不适用。
        seam_kappa: 图割 D(0) 的拓扑场权重系数（管线常量，体素单位）。
        fill_down: 下凹型垫底回填——仅桥接槽底与下方最高残留环境体素
            之间的空隙；下方为空时不延伸，绝不到世界基面。默认 True。
            托底段（支撑顶..槽底）只作防悬空的几何支撑，**不标概念
            provenance**——外观由环境条件给当地岩土；[槽底,水面]
            才是概念本体，避免侧视出现贯穿到世界底部的厚墙。
        seam_wmin: 图割标注的亚分辨率回退阈值（w 低于它则判 1 也回退
            环境——水深亚体素的边际柱只产生断开的岸线碎屑）。
        seam_delete_w: 图割 D(1) 删除环境内容项的权重（管线常量；0.1 =
            墨迹即指令、仅对极高内容保留微弱豁免——全额 1.0 会把建成区
            水道挤窄到强制芯、被楼群遮挡发白，demo34 入流段教训）。
    Returns:
        ``(coords, prov, stats)``；prov [X,Y,Z] int8，概念体素=1。
    """
    arr = _as_np4(env_coords)
    wm = np.asarray(w_map, dtype=np.float64)
    p0, p1 = wm.shape
    if not (0.0 < clear_thresh <= 1.0):
        raise ValueError("clear_thresh must be in (0, 1]")
    if base_surface not in ("smooth", "harmonic"):
        raise ValueError(f"base_surface must be 'smooth'|'harmonic', got {base_surface!r}")
    g = estimate_ground_map(arr, (p0, p1), ground_pct=ground_pct, smooth_k=smooth_k)
    band = wm > float(band_thresh)
    if base_surface == "harmonic":
        B = _harmonic_base_surface(g, band, anchor=base_anchor)
    else:
        paths = band_paths(band)
        B = _smooth_base_surface(g, paths, band, smooth_win=smooth_win)
    S = wm * B + (1.0 - wm) * g  # 肩部羽化：w→0 回环境地形

    # 概念偏移（供体实测统计；缺省按规则取）
    ds = depth_stats or {}
    delta = float(np.clip(abs(float(ds.get("bot_dev_p10", -1.0))), 1.0, max_dig))
    thick = float(ds.get("fill_thick_median", delta))

    top_col = np.full((p0, p1), -np.inf, dtype=np.float64)
    if arr.shape[0] > 0:
        np.maximum.at(
            top_col,
            (np.clip(arr[:, 1], 0, p0 - 1), np.clip(arr[:, 2], 0, p1 - 1)),
            arr[:, 3].astype(np.float64),
        )

    # 环境切割：keep z ≤ cut；带芯切到概念表面（下凹型 = B−δ，贴地型 = B），
    # 带外全留。下凹型必须切到水面而非 B——否则水柱被地壳盖住。
    top_safe = np.nan_to_num(top_col, nan=np.inf)
    seam_L = None
    if polarity < 0 and seam_cut:
        if slope_cut:
            raise ValueError("seam_cut 与 slope_cut 互斥（肩带策略二选一）")
        # 图割肩带：逐柱二元归属（切到概念面+放置 vs 保持环境），max-flow
        # 全局最优。缝自动沿「地面≈概念面」等高线走（自然岸线），绕开高柱
        # ——(1−w) 渐缩在肩带留下的暴露地壳带（白环总根源）被构造性消除：
        # L=1 柱切到水面（暴露面即水）、L=0 柱完全不切（无新表面）。
        surf_grid = S - wm * delta
        bed_grid = surf_grid - wm * thick
        gf = _fill_nan_nearest(g)
        env_surf = np.where(np.isfinite(top_col), top_col, gf)
        from core.topo_seamcut import seam_cut_labels as _seam_cut_labels

        seam_L, seam_info = _seam_cut_labels(
            wm, surf_grid, bed_grid, env_surf, gf,
            core_thresh=float(band_thresh), kappa=float(seam_kappa),
            delete_w=float(seam_delete_w),
        )
        # 亚分辨率岸线碎屑抑制：w < seam_wmin 的边际柱即使被图割判 1，
        # 其设计水深 w·δ 也只有百分之几体素——放置只会产生与主水体断开的
        # 孤立碎屑（demo37 碎块 107/108 根因），切割又无水覆盖会露出地壳。
        # 这类柱整体回退为环境（不切不放）——岸线读数仍由图割主导。
        seam_L = seam_L & (wm >= float(seam_wmin))
        cut = np.where(seam_L, np.minimum(surf_grid, top_safe), top_safe)
    elif polarity < 0 and slope_cut:
        # Lipschitz 坡度受限：以带芯概念面 B−δ 为种子沿 4 邻域以 λ 爬升的
        # 锥形下包络，再被原柱顶封顶（包络 ≥ top_col 处不切——带外严格不
        # 变）。种子必须取带芯而非概念区：用 S−wδ 种子会把肩带高柱（树）
        # 全部伐到近地面、创面反而更宽（demo5 第一轮实测白边 8812→20646）。
        # 带芯切口 clamp 到放置面 S−wδ，保证水柱不被地壳盖住。
        surf = B - delta
        cone_seed = np.full((p0, p1), np.inf)
        cone_seed[band] = surf[band]
        cut = cone_envelope(cone_seed, slope_lambda)
        cut = np.minimum(cut, top_safe)
        cut[band] = np.minimum(cut[band], (S - wm * delta)[band])
    else:
        surf_base = B if polarity >= 0 else B - delta
        cut = np.nan_to_num(wm * surf_base + (1.0 - wm) * top_col, nan=np.inf)
        if polarity >= 0:
            # 贴地型：肩带（w<clear_thresh）不切——保持环境逐位原样
            # （放置也只发生在带芯，见下；切割-放置同阈值对齐 clear_thresh）。
            cut = np.where(wm >= float(clear_thresh), cut, top_safe)
        elif float(bank_h) > 0.0:
            # 下凹型岸沿齐平：切割线上限压到 surf+bank_h（高柱只露浅水
            # stump，暴露地壳由强发射水体素覆盖——bank_h  docstring 机理）。
            # 只作用于带内（w>0）柱：带外 surf_grid=g，min 会误砍高于
            # g+bank_h 的合法地形（单测 test_bank_trim_offband_intact 守住）。
            surf_grid = S - wm * delta
            trim = np.minimum(cut, surf_grid + float(bank_h))
            cut = np.where(wm > float(W_EPS), trim, cut)
    keep_env = np.ones(arr.shape[0], dtype=bool)
    if arr.shape[0] > 0:
        ex = np.clip(arr[:, 1], 0, p0 - 1)
        ey = np.clip(arr[:, 2], 0, p1 - 1)
        keep_env = arr[:, 3].astype(np.float64) <= cut[ex, ey]

    # 每柱残留环境的最高点。若它低于槽底，两点之间才是需要桥接的支撑
    # 空隙；没有下方支撑时不向世界底部制造厚墙。
    kept_max = np.full((p0, p1), -np.inf, dtype=np.float64)
    if arr.shape[0] > 0 and bool(keep_env.any()):
        np.maximum.at(
            kept_max, (ex[keep_env], ey[keep_env]),
            arr[keep_env, 3].astype(np.float64),
        )

    # 放置概念体素：贴地型薄板只贴带芯（w ≥ clear_thresh，与肩带切割同
    # 口径——road 板覆肩带偏宽的修复）；下凹型保留 W_EPS（tapered 岸坡）。
    prov = np.zeros((p0, p1, z_hi - z_lo + 1), dtype=np.int8)
    add: list[tuple[int, int, int]] = []
    add_concept: list[bool] = []  # 托底支撑（ False ）与概念本体（ True ）分开登记
    if polarity >= 0:
        cols = np.argwhere(wm >= float(clear_thresh))
    elif seam_L is not None:
        cols = np.argwhere(seam_L)  # 图割肩带：标注 1 的柱才放置
    else:
        cols = np.argwhere(wm > float(W_EPS))
    for x, y in cols:
        w = float(wm[x, y])
        s_eff = S[x, y]
        if polarity < 0:
            surf = s_eff - w * delta
            bed = surf - w * thick
            lo, hi = int(np.floor(bed)), int(np.floor(surf))
            if float(bank_h) > 0.0:
                c = float(cut[x, y])
                if np.isfinite(c):
                    hi = max(hi, min(int(np.floor(c)), z_hi))
            # 仅当下方残留环境的最高点与槽底之间有空隙时桥接该空隙。
            # 支撑底 = kept_max+1，与既有环境面直接 6-邻接；下方为空则
            # 不延伸。z_lo 仅作数值边界，不再是几何支撑目标。
            lo_concept = lo  # 概念层底（回填前）：[lo_concept, hi] 是概念本体
            if fill_down and np.isfinite(kept_max[x, y]) and kept_max[x, y] < lo:
                lo = int(kept_max[x, y]) + 1
        else:
            lo, hi = int(np.floor(s_eff)), int(np.floor(s_eff)) + int(plate_h) - 1
            lo_concept = lo
        lo = max(lo, z_lo)
        hi = min(hi, z_hi)
        for z in range(lo, hi + 1):
            add.append((0, int(x), int(y), z))
            # 托底段 [lo, lo_concept) 只是防悬空的几何支撑，不是概念本体：
            # 不标 provenance（=环境），外观由环境条件给当地岩土基质；
            # 概念颜色只属于实际概念层，支撑不会变成侧视概念色帷幕。
            add_concept.append(bool(z >= lo_concept))
    parts = [arr[keep_env]]
    if add:
        a = np.asarray(add, dtype=np.int64)
        ac = np.asarray(add_concept, dtype=bool)
        prov[a[ac, 1], a[ac, 2], a[ac, 3] - z_lo] = 1
        parts.append(a)
    out = np.concatenate(parts, axis=0)
    key = (out[:, 1] * p1 + out[:, 2]) * (z_hi - z_lo + 1) + (out[:, 3] - z_lo)
    uniq = np.unique(key)
    res = np.zeros((uniq.shape[0], 4), dtype=np.int64)
    res[:, 1] = uniq // ((z_hi - z_lo + 1) * p1)
    res[:, 2] = (uniq // (z_hi - z_lo + 1)) % p1
    res[:, 3] = uniq % (z_hi - z_lo + 1) + z_lo
    stats = {
        "delta": delta,
        "thick": thick,
        "n_concept_cols": int(len(cols)),
        "n_env_dropped": int((~keep_env).sum()),
        "cut_grid": cut,
    }
    if seam_L is not None:
        stats["seam"] = seam_info
    # H0 条形码（方向 C，纯测量）：带域曲面的持续同调——大合并高度 = 断带
    # 的位置与尺度，用于质量门与 A/B 对比。
    from core.topo_persistence import surface_h0_barcode

    bc = surface_h0_barcode(S, band)
    stats["surface_h0"] = {
        "n_components": bc["n_components"],
        "summary": bc["summary"],
        "top_gaps": bc["merges"][:5],
    }
    return res, prov, stats
