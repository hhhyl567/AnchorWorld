"""
Tile Cutting —— SynCity 边界切片逻辑的 numpy 移植 (Build28)。

**为什么单独移一层**：
SynCity 原版 `tile_cutting.py` 用 `trellis.representations.gaussian.Gaussian`
+ PyTorch tensor 操作，跑一次要 CUDA + trellis 全栈就位。我们的 blend 阶段
其实只需要一个纯 numpy 版：从 `<x,y>/mesh.ply` 里按 RGB / z 双阈值找 tile
边界，返回一个 `cuts` dict 就够了。

**流程**（对每 tile mesh.ply）：

1. 读 PLY 得 `xyz`、`f_dc_{0,1,2}`（SH 系数）。SH→RGB 用 `f_dc * 0.28209 + 0.5`。
2. 沿 x 或 y 轴分 `num_bins` 个 bin，从外向内扫，找出 **RGB 突变** 与 **z 突变**
   两条边界：
   - `rgb_boundary` = 当 bin 平均颜色相对"干净边缘参考色"距离超过 `rgb_threshold * max_dist`
   - `z_boundary` = 当 bin max_z 超过"干净边缘 max_z" + `z_threshold`
3. 4 侧都跑一次 → `find_cuts` 汇总，通过 `ensure_squareness` 确保 xy 对称。

**输出契约**（与 SynCity `blend_gaussians.load_gaussian_from_tile` 完全一致）：
```
{
  "rgb_cut":          {"min_x", "max_x", "min_y", "max_y"},
  "z_preserving_cut": {"min_x", "max_x", "min_y", "max_y"},
  "avg_z":            float
}
```

**为什么 Build28 才做这层**：Build17-19 用 `edge_fade` 纯几何羽化避开了它,
效果 OK 但 seam 有细微色带 (羽化区把两 tile 都变半透明,重叠区看起来发灰)。
`z_preserving_crop` 是 SynCity 的正解:把每个 tile 顶部保留满,只裁掉近 z=0
的地面重叠 —— 相邻 tile 直接顶部拼接,没有羽化损耗。见 [[stylemorphworld-
build28-changes]]。
"""

from __future__ import annotations

from typing import Any

import numpy as np


# TRELLIS Gaussian SH 系数 → sRGB 的一阶项
SH_C0 = 0.28209479177387814


def _sh_to_rgb(f_dc: np.ndarray) -> np.ndarray:
    """SH0 系数 → 未 gamma 校正的线性 RGB，clip 到 [0,1]。"""
    return np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0)


def _color_distance(c1: np.ndarray, c2: np.ndarray) -> float:
    return float(np.linalg.norm(c1 - c2))


def _bin_edges(values: np.ndarray, num_bins: int) -> np.ndarray:
    return np.linspace(values.min(), values.max(), num_bins + 1, dtype=np.float32)


def _bin_avg_color(values: np.ndarray, rgb: np.ndarray, lo: float, hi: float) -> np.ndarray | None:
    """返回 bin 内点的 RGB 均值；bin 为空返回 None。"""
    m = (values >= lo) & (values <= hi)
    if not m.any():
        return None
    return rgb[m].mean(axis=0)


def find_boundary(
    xyz: np.ndarray,
    rgb: np.ndarray,
    axis: str = "x",
    side: str = "min",
    num_bins: int = 128,
    rgb_threshold: float = 0.5,
    z_threshold: float = 0.05,
    clean_tolerance: float = 3.5e-2,
) -> tuple[float | None, float | None, float]:
    """沿 ``axis``('x' or 'y') 从 ``side``('min' or 'max') 向内扫，返回:

        (rgb_boundary, z_boundary, max_z_value_of_clean_edge)

    行为跟 SynCity 原版对齐，注意坐标约定：
    - SynCity Gaussian 里 xyz 的 z 是 up（y 在 TRELLIS convention 里是 up,
      但 SynCity 走 blender 后 z-up）—— 这里直接把 xyz 第 3 维当高度用。
    - 若 ``side == 'min'``：从下界向内扫；``side == 'max'``：从上界向内扫。

    ``rgb_boundary`` / ``z_boundary`` 可能返回 None（该侧没找到明确断层）,
    此时调用方通常回退到轴的 min / max 本身（表示"整条边都干净"）。
    """
    if axis == "x":
        col = 0
    elif axis == "y":
        col = 1
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")

    # 复用 SynCity 的 valid_mask：跳过最底 2e-2 的地面点（避免 z 抖动干扰）
    z_col = xyz[:, 2]
    valid = z_col > z_col.min() + 2e-2
    xyz_v = xyz[valid]
    rgb_v = rgb[valid]
    if xyz_v.shape[0] == 0:
        return None, None, float(z_col.max())

    values = xyz_v[:, col]
    edges = _bin_edges(values, num_bins)

    # "干净边"参考区：距 min/max 在 clean_tolerance 之内
    if side == "min":
        clean_mask = edges < values.min() + clean_tolerance
        order = range(num_bins)
    else:
        clean_mask = edges > values.max() - clean_tolerance
        order = range(num_bins - 1, -1, -1)

    # 干净区 max_z 参考（用于 z_boundary 阈值判定）
    ref_max_z = -np.inf
    for i in range(num_bins):
        if clean_mask[i]:
            m = (values >= edges[i]) & (values < edges[i + 1])
            if m.any():
                ref_max_z = max(ref_max_z, float(xyz_v[m][:, 2].max()))
    if not np.isfinite(ref_max_z):
        ref_max_z = float(xyz_v[:, 2].max())

    # 干净区参考色（对每 bin 取均值再取参考区均值）
    ref_colors = []
    for i in order:
        if clean_mask[i]:
            c = _bin_avg_color(values, rgb_v, float(edges[i]), float(edges[i + 1]))
            if c is not None:
                ref_colors.append(c)
    if not ref_colors:
        # 极端小 tile —— 拿全局均色兜底
        ref_color = rgb_v.mean(axis=0)
    else:
        ref_color = np.stack(ref_colors).mean(axis=0)

    # 首扫：找出全轨迹上"最大偏色 distance"作为动态阈值分母
    all_dists = []
    for i in order:
        c = _bin_avg_color(values, rgb_v, float(edges[i]), float(edges[i + 1]))
        if c is not None:
            all_dists.append(_color_distance(c, ref_color))
    if not all_dists:
        return None, None, ref_max_z
    max_dist = max(all_dists)
    rgb_thresh_abs = max_dist * rgb_threshold

    # 主扫：从边缘向内，遇到 rgb / z 突变就锁定 boundary
    rgb_boundary: float | None = None
    z_boundary: float | None = None
    for i in order:
        if clean_mask[i]:
            continue
        lo = float(edges[i])
        hi = float(edges[i + 1])
        m = (values >= lo) & (values <= hi)
        if not m.any():
            continue
        c = _bin_avg_color(values, rgb_v, lo, hi)
        if c is None:
            continue
        # rgb 突变
        if rgb_boundary is None and _color_distance(c, ref_color) > rgb_thresh_abs:
            rgb_boundary = lo if side == "min" else hi
            if z_boundary is None:
                z_boundary = rgb_boundary
        # z 突变
        bin_max_z = float(xyz_v[m][:, 2].max())
        if z_boundary is None and (bin_max_z - ref_max_z) > z_threshold:
            z_boundary = lo if side == "min" else hi
        if rgb_boundary is not None and z_boundary is not None:
            break

    return rgb_boundary, z_boundary, ref_max_z


def ensure_squareness(min_rgb, max_rgb, min_z, max_z, mode: str = "aggressive"):
    """把 xy 两轴的裁剪窗对齐成正方形 —— SynCity 用 aggressive (相互收敛),
    过小时回退 conservative (相互扩张)。这里我们提供两种模式一致的接口。
    """
    min_x_rgb, min_y_rgb = min_rgb
    max_x_rgb, max_y_rgb = max_rgb
    min_x_z, min_y_z = min_z
    max_x_z, max_y_z = max_z

    if mode == "aggressive":
        min_x_rgb, max_x_rgb = max(min_x_rgb, min_y_rgb), min(max_x_rgb, max_y_rgb)
        min_x_z, max_x_z = max(min_x_z, min_y_z), min(max_x_z, max_y_z)
    elif mode == "conservative":
        min_x_rgb, max_x_rgb = min(min_x_rgb, min_y_rgb), max(max_x_rgb, max_y_rgb)
        min_x_z, max_x_z = min(min_x_z, min_y_z), max(max_x_z, max_y_z)
    else:
        raise ValueError(f"mode must be 'aggressive' or 'conservative', got {mode!r}")

    return (
        (min_x_rgb, min_x_rgb),  # both axes same in output (y = x after squaring)
        (max_x_rgb, max_x_rgb),
        (min_x_z, min_x_z),
        (max_x_z, max_x_z),
    )


def find_cuts_from_vertex(v: np.ndarray, num_bins: int = 128,
                          rgb_threshold: float = 0.5,
                          z_threshold: float = 0.05) -> dict[str, Any]:
    """从 PLY vertex structured array 抽出 SynCity 兼容的 cuts dict。

    ``v`` 必须至少含字段 ``x, y, z, f_dc_0, f_dc_1, f_dc_2``。

    返回
    ----
    ```
    {
      "rgb_cut":          {"min_x", "max_x", "min_y", "max_y"},
      "z_preserving_cut": {"min_x", "max_x", "min_y", "max_y"},
      "avg_z": float,
    }
    ```
    如果任何 boundary 未检出，用轴的 min/max 兜底（表示"该侧不需要裁剪"）。
    这样 downstream apply_cuts 拿到的结果始终是合法窗口。
    """
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)
    rgb = _sh_to_rgb(f_dc)

    ax_min = {"x": float(xyz[:, 0].min()), "y": float(xyz[:, 1].min())}
    ax_max = {"x": float(xyz[:, 0].max()), "y": float(xyz[:, 1].max())}

    def _default(side: str, axis: str) -> float:
        return ax_min[axis] if side == "min" else ax_max[axis]

    results: dict[str, dict[str, float]] = {"rgb": {}, "z": {}}
    z_refs = []
    for axis in ("x", "y"):
        for side in ("min", "max"):
            rb, zb, ref_max_z = find_boundary(
                xyz, rgb, axis=axis, side=side, num_bins=num_bins,
                rgb_threshold=rgb_threshold, z_threshold=z_threshold,
            )
            results["rgb"][f"{side}_{axis}"] = float(rb) if rb is not None else _default(side, axis)
            results["z"][f"{side}_{axis}"] = float(zb) if zb is not None else _default(side, axis)
            z_refs.append(ref_max_z)

    avg_z = float(np.mean(z_refs))

    return {
        "rgb_cut": {
            "min_x": results["rgb"]["min_x"],
            "max_x": results["rgb"]["max_x"],
            "min_y": results["rgb"]["min_y"],
            "max_y": results["rgb"]["max_y"],
        },
        "z_preserving_cut": {
            "min_x": results["z"]["min_x"],
            "max_x": results["z"]["max_x"],
            "min_y": results["z"]["min_y"],
            "max_y": results["z"]["max_y"],
        },
        "avg_z": avg_z,
    }


def apply_cuts(v: np.ndarray, cuts: dict[str, Any]) -> np.ndarray:
    """把 ``find_cuts_from_vertex`` 的结果作用到 vertex 数组上,返回筛后的 vertex。

    等价于 SynCity ``load_gaussian_from_tile`` 里的组合:

        g = g.crop(x_range=(min_x_z, max_x_z), y_range=(min_y_z, max_y_z))
        g = z_preserving_crop(g, x_range=(min_x_rgb, max_x_rgb),
                               y_range=(min_y_rgb, max_y_rgb),
                               z_range=(avg_z, 0.5))

    也就是:先在 xy 上按 z_preserving_cut 硬裁, 然后再把 rgb_cut 窗口外
    **但 z 在 [avg_z, 0.5] 之间**的点保留(顶部结构不丢)。
    """
    zc = cuts["z_preserving_cut"]
    rc = cuts["rgb_cut"]
    avg_z = float(cuts["avg_z"])
    z_hi_keep = 0.5  # 与 SynCity 一致的顶部保留上限

    x = v["x"]
    y = v["y"]
    z = v["z"]

    # Step 1: z_preserving_cut 作硬边界(SynCity 里 g.crop)
    hard_mask = (
        (x >= zc["min_x"]) & (x <= zc["max_x"])
        & (y >= zc["min_y"]) & (y <= zc["max_y"])
    )
    # Step 2: rgb_cut 更收紧 xy, 但顶部结构 (z ∈ [avg_z, z_hi_keep]) 无条件保留
    rgb_mask = (
        (x >= rc["min_x"]) & (x <= rc["max_x"])
        & (y >= rc["min_y"]) & (y <= rc["max_y"])
    )
    top_keep = (z >= avg_z) & (z <= z_hi_keep)
    final_mask = hard_mask & (rgb_mask | top_keep)
    return v[final_mask].copy()
