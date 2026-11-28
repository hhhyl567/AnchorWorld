"""
blend_wrapper —— 把每 tile 的 .ply 合并成一个场景 .ply。

四条路径,由高到低"越正规":
1. **Phase 1g 真 SynCity 路径** (``stitch_images or stitch_slats``,
   ``SMW_SYNCITY_STUB`` 未设):调 ``syncity.blend_gaussians.merge_gaussians``,
   需要 Blender + FLUX server。
2. **Build28 syncity_cuts 路径** (``use_syncity_cuts=True``):走本仓库的
   ``core/tile_cutting`` + ``pipeline/tile_boundary`` 得到 SynCity 兼容的
   ``cuts.json``,在 concat 前用 ``apply_cuts`` 做 **z-preserving crop**。
   相邻 tile 顶部结构无损、地面重叠区被裁除,**seam 处没有羽化损耗**。
   纯 numpy,不需要 Blender / FLUX。
3. **edge_fade 路径** (``edge_fade=True``):Build17 起的纯几何 opacity
   羽化。轻但视觉上 seam 会有半透明色带。默认在 ``SMW_SYNCITY_STUB=1``
   降级里使用。
4. **MVP naive concat** (什么 flag 都不给):每 tile 平移 xyz 后直接叠加。
   适合 dry-run 或调试。

组合关系
--------
- ``use_syncity_cuts`` 与 ``edge_fade`` 可以叠加(cuts 先裁掉冗余点,
  edge_fade 再对留下的边界点羽化透明度);默认 cuts 已经足够,
  不必再叠 edge_fade。
- ``SMW_SYNCITY_STUB=1`` **仍然会走 cuts** 如果 ``use_syncity_cuts=True``,
  只有 ``stitch_images/stitch_slats`` 会被降级 —— cuts 是我们自己实现的,
  不依赖 Blender。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from core import _env  # noqa: F401
from core.tile_cutting import apply_cuts, find_cuts_from_vertex


# 单 tile 的世界坐标跨度（一个网格单元的物理尺寸）。跟 SynCity 保持一致 = 1.0
TILE_SPAN_XZ = 1.0

# edge_fade 默认强度。**如果修这两个数,同步改 tests/test_blend_wrapper_edge_fade.py
# 里的 fade_frac 常量**(单测按 0.08 挑边界样本)。Build19 起可以在 config
# `blend.edge_fade_frac / blend.edge_fade_logit` 里覆盖,不必再改代码。
DEFAULT_EDGE_FADE_FRAC = 0.08
DEFAULT_EDGE_FADE_LOGIT = 2.5


def _edge_fade_opacity(v: np.ndarray, tile_span: float,
                        fade_frac: float = DEFAULT_EDGE_FADE_FRAC,
                        fade_logit: float = DEFAULT_EDGE_FADE_LOGIT,
                        neighbors: tuple[bool, bool, bool, bool] = (True, True, True, True),
                       ) -> np.ndarray:
    """把 vertex structured-array 里靠近**面向邻居**的 tile 边界的点的 `opacity`
    logit 减 fade_logit,让 sigmoid(opacity) 从 ~0.88 降到 ~0.15。

    输入 `v` 是**已经平移过**的 vertex 数组吗?**不是**。为了让"距离边界"好算,
    这个函数应在**平移前**调用,x/z 在 [-tile_span/2, +tile_span/2] 附近。

    ``neighbors`` = (pos_x, neg_x, pos_z, neg_z) 声明**该 tile 哪几条边有邻居**;
    只有面向邻居的边会被羽化。这修正 Build17 的一个 seam 视觉 bug:场景**外围**
    的 4 条边本来没有邻居 tile,原本无差别羽化会让整个网格边缘看起来在慢慢
    收缩变透明。现在只在 tile-间的 seam 平面上羽化,场景外轮廓保持满不透明。

    fade 衰减是线性的(单侧):
        对每条**面向邻居**的边 (例如 +x 侧),
        edge_dist_side = tile_span/2 - x        # 该点到该边的距离
        w = clip(edge_dist_side / (fade_frac * tile_span), 0, 1)
        opacity 减量选**所有 side 里 w 最小的那个**,即最靠近某条邻居边的点降得最多。
    """
    half = tile_span / 2.0
    fade_band = max(fade_frac * tile_span, 1e-6)
    pos_x, neg_x, pos_z, neg_z = neighbors
    # 每侧到该边的欧氏距离(投影), 若无邻居填 +inf 相当于不羽化。
    inf = np.full_like(v["x"], np.inf, dtype=np.float32)
    dist_pos_x = (half - v["x"]).astype(np.float32) if pos_x else inf   # +x 侧到 +x 边的距离
    dist_neg_x = (v["x"] + half).astype(np.float32) if neg_x else inf   # -x 侧
    dist_pos_z = (half - v["z"]).astype(np.float32) if pos_z else inf
    dist_neg_z = (v["z"] + half).astype(np.float32) if neg_z else inf
    # 到最近**邻居边**的距离
    edge_dist = np.minimum(np.minimum(dist_pos_x, dist_neg_x),
                            np.minimum(dist_pos_z, dist_neg_z))
    w = np.clip(edge_dist / fade_band, 0.0, 1.0)
    v = v.copy()
    v["opacity"] = v["opacity"] - (1.0 - w).astype(v["opacity"].dtype) * fade_logit
    return v


def _translate_ply(ply_path: str, tx: float, tz: float,
                    edge_fade: bool = False, tile_span: float = TILE_SPAN_XZ,
                    neighbors: tuple[bool, bool, bool, bool] = (True, True, True, True),
                    fade_frac: float = DEFAULT_EDGE_FADE_FRAC,
                    fade_logit: float = DEFAULT_EDGE_FADE_LOGIT,
                    syncity_cuts: dict | None = None,
                    ):
    """加载一个 .ply，平移 xyz(x,y,z) 里的 x 和 z 分量。返回 PlyElement 数据。

    注意：SynCity 用 (x-cx, y-cy, 0) 平移 —— 我们平移到 (tx, y_orig, tz)。
    TRELLIS Gaussian 是 Y-up，所以水平平面是 XZ；tx/tz 分别是 x/z 偏移。

    若 edge_fade=True,在平移**前**先羽化 opacity(此时 x/z 还是 tile-local)。
    `neighbors` = (pos_x, neg_x, pos_z, neg_z),只羽化面向邻居的边。
    `fade_frac`/`fade_logit` 见 `_edge_fade_opacity`,Build19 起可 config 覆盖。

    若 ``syncity_cuts`` 给出 (Build28),在**平移前 & edge_fade 前**先按
    SynCity 兼容的 z-preserving crop 裁一遍,把 tile 边缘冗余 gaussian
    砍掉。之后 edge_fade 会作用在裁剪后的点上,两条路径可组合。
    """
    from plyfile import PlyData

    ply = PlyData.read(ply_path)
    v = ply["vertex"].data.copy()  # structured array
    if syncity_cuts is not None:
        v = apply_cuts(v, syncity_cuts)
    if edge_fade:
        v = _edge_fade_opacity(v, tile_span=tile_span, neighbors=neighbors,
                                fade_frac=fade_frac, fade_logit=fade_logit)
    v["x"] = v["x"] + tx
    v["z"] = v["z"] + tz
    return ply, v


def _concat_ply(tile_paths: list[dict], out_path: str,
                 edge_fade: bool = False, tile_span: float = TILE_SPAN_XZ,
                 fade_frac: float = DEFAULT_EDGE_FADE_FRAC,
                 fade_logit: float = DEFAULT_EDGE_FADE_LOGIT,
                 syncity_cuts_map: dict | None = None,
                 ) -> None:
    """把多个 tile 的 .ply 平移后 concat。

    tile_paths: [{"ply": path, "tx": float, "tz": float,
                  "neighbors": (pos_x, neg_x, pos_z, neg_z)}, ...]

    ``neighbors`` 若缺省默认四边都有邻居(向后兼容旧调用点,主要是老单测)。
    生产 `run()` 会显式填成每 tile 的真实邻居掩码。
    ``fade_frac`` / ``fade_logit`` 从 `run()` 转发,允许 config `blend` 段覆盖。
    ``syncity_cuts_map`` 若给出 (Build28), 形如 ``{"(x,y)": cuts_dict}``,
    每 tile 平移前按 cuts 做 z-preserving crop。
    """
    from plyfile import PlyData, PlyElement

    arrays = []
    header_source = None
    for t in tile_paths:
        neighbors = t.get("neighbors", (True, True, True, True))
        key = t.get("key")
        cuts = syncity_cuts_map.get(key) if (syncity_cuts_map and key) else None
        ply, v = _translate_ply(t["ply"], t["tx"], t["tz"],
                                edge_fade=edge_fade, tile_span=tile_span,
                                neighbors=neighbors,
                                fade_frac=fade_frac, fade_logit=fade_logit,
                                syncity_cuts=cuts)
        arrays.append(v)
        if header_source is None:
            header_source = ply
    merged = np.concatenate(arrays)
    el = PlyElement.describe(merged, "vertex")
    PlyData([el], text=False).write(out_path)


def run(
    out_dir: str,
    grid_shape: tuple[int, int],
    compute_rescaled: bool = True,
    stitch_images: bool = False,
    stitch_slats: bool = False,
    gradio_url: str = "http://127.0.0.1:7860",
    prefix: str | None = None,
    tile_span: float = TILE_SPAN_XZ,
    edge_fade: bool = False,
    fade_frac: float = DEFAULT_EDGE_FADE_FRAC,
    fade_logit: float = DEFAULT_EDGE_FADE_LOGIT,
    use_syncity_cuts: bool = False,
    cuts_num_bins: int = 128,
    cuts_rgb_threshold: float = 0.5,
    cuts_z_threshold: float = 0.05,
) -> str:
    """把 <out_dir>/<x>,<y>/mesh.ply 合并成 <out_dir>/gaussians_scene.ply。

    Args:
        out_dir: 含 <x>,<y>/mesh.ply 的目录
        grid_shape: (W, H)，需与 config `grid: {w, h}` 一致
        compute_rescaled: MVP simple path 里当占位（Phase 1g 才用到）
        stitch_images: 边界 FLUX inpainting（Phase 1g 打开;`SMW_SYNCITY_STUB=1` 时降级）
        stitch_slats: 边界 SLAT stitching（Phase 1g 打开;`SMW_SYNCITY_STUB=1` 时降级）
        gradio_url: FLUX server URL（Phase 1g 用）
        prefix: SynCity 兼容 `--prefix` 参数（Phase 1g 用）
        tile_span: 单 tile 世界尺度（默认 1.0）
        edge_fade: 若 True,concat 前先羽化每 tile 边界 opacity。
        fade_frac: 羽化带宽度占 tile_span 的比例(默认 0.08)。0 → 无羽化。
            config 里通过 `blend.edge_fade_frac` 覆盖。
        fade_logit: 羽化区最低点相对未羽化点的 opacity logit 减量(默认 2.5,
            sigmoid(2.0) ≈ 0.88 → sigmoid(-0.5) ≈ 0.38)。config `blend.edge_fade_logit` 覆盖。
        use_syncity_cuts: **Build28** 新增。若 True, 在 concat 前先对每个 tile
            跑 SynCity 兼容的 find_cuts → apply_cuts (z-preserving crop),把
            tile 边缘冗余 gaussian 裁除。裁完的 tile 顶部结构完整,地面重叠
            消失。**推荐路径**,不需要 Blender / FLUX,纯 numpy。写盘产物:
            ``<tile>/cuts.json`` + ``<out_dir>/cuts_index.json``。
        cuts_num_bins/cuts_rgb_threshold/cuts_z_threshold: 转发给
            ``core.tile_cutting.find_cuts_from_vertex``。

    Returns:
        <out_dir>/gaussians_scene.ply 的绝对路径
    """
    out_dir = str(out_dir)
    W, H = grid_shape
    cx = (W - 1) / 2
    cy = (H - 1) / 2

    tile_paths = []
    grid_info = []
    for y in range(H):
        for x in range(W):
            ply = os.path.join(out_dir, f"{x},{y}", "mesh.ply")
            if not os.path.exists(ply):
                raise FileNotFoundError(f"缺 tile ply: {ply}")
            tx = (x - cx) * tile_span
            tz = (y - cy) * tile_span
            # 只羽化面向邻居的边:场景外围保持满不透明。Build18 修复的 seam bug ——
            # (pos_x, neg_x, pos_z, neg_z) = 该 tile 在 +x / -x / +z / -z 是否有邻居。
            neighbors = (x < W - 1, x > 0, y < H - 1, y > 0)
            tile_paths.append({
                "ply": ply, "tx": tx, "tz": tz,
                "neighbors": neighbors, "key": f"{x},{y}",
            })
            grid_info.append({"x": x, "y": y, "tx": tx, "tz": tz,
                              "neighbors": list(neighbors)})

    # 写 grid_info.json，方便 debug 也可为 Phase 1g SynCity path 提供输入
    with open(os.path.join(out_dir, "grid_info.json"), "w") as f:
        json.dump(grid_info, f, indent=2)

    # Build28: syncity_cuts 路径 —— 先算 cuts, 再在 concat 时应用
    syncity_cuts_map: dict[str, dict] | None = None
    if use_syncity_cuts:
        # 延后 import 避免循环依赖 (pipeline.tile_boundary 也 import blend_wrapper 的常量)
        from pipeline.tile_boundary import run as tile_boundary_run
        tb = tile_boundary_run(
            out_dir=out_dir, grid_shape=(W, H),
            num_bins=cuts_num_bins, rgb_threshold=cuts_rgb_threshold,
            z_threshold=cuts_z_threshold, apply_inplace=False,
        )
        syncity_cuts_map = {f"{t['x']},{t['y']}": t["cuts"] for t in tb["tiles"]}

    if stitch_images or stitch_slats:
        if os.environ.get("SMW_SYNCITY_STUB"):
            # 无 Blender / 无 FLUX server 的环境:降级为纯几何 edge_fade concat。
            # 保证 stitch_images=true 的 config 也能走完,让 stub 也能测端到端。
            # 若同时 use_syncity_cuts=True,cuts 仍会被应用(不需要 Blender)。
            print("[blend_wrapper] SMW_SYNCITY_STUB=1 -> 降级为 edge_fade concat"
                  f"{' + syncity_cuts' if syncity_cuts_map else ''}")
            out_ply = os.path.join(out_dir, "gaussians_scene.ply")
            _concat_ply(tile_paths, out_ply, edge_fade=True, tile_span=tile_span,
                         fade_frac=fade_frac, fade_logit=fade_logit,
                         syncity_cuts_map=syncity_cuts_map)
            return out_ply

        # Phase 1g：委托给 SynCity 的完整 merge_gaussians
        _run_syncity_merge(out_dir, grid_info, compute_rescaled, stitch_images, stitch_slats, gradio_url, prefix)
        # SynCity 输出通常是 <prefix>/gaussians.ply 或类似
        out_ply = os.path.join(out_dir, "gaussians_scene.ply")
        return out_ply

    # MVP：单纯的 translate + concat(可选 edge_fade / syncity_cuts)
    out_ply = os.path.join(out_dir, "gaussians_scene.ply")
    _concat_ply(tile_paths, out_ply, edge_fade=edge_fade, tile_span=tile_span,
                 fade_frac=fade_frac, fade_logit=fade_logit,
                 syncity_cuts_map=syncity_cuts_map)
    return out_ply


def _run_syncity_merge(out_dir: str, grid_info: list[dict], compute_rescaled: bool,
                      stitch_images: bool, stitch_slats: bool, gradio_url: str, prefix: str | None):
    """Phase 1g：委托到 SynCity 的完整 merge_gaussians（含 Blender 抽 tile 高度、
    FLUX inpainting 或 SLAT stitching）。

    需要 Blender 3.6.19 在 Base_code/syncity/blender-3.6.19-linux-x64/blender。
    """
    from syncity import blend_gaussians  # type: ignore

    # SynCity 期待 grid.json（列表），schema 略有不同
    syncity_grid = [{"x": g["x"], "y": g["y"]} for g in grid_info]
    grid_json = os.path.join(out_dir, "grid.json")
    with open(grid_json, "w") as f:
        json.dump(syncity_grid, f)

    blender_path = os.path.join(
        _env.BASE_CODE, "syncity", "blender-3.6.19-linux-x64", "blender"
    )

    blend_gaussians.merge_gaussians(
        prefix=out_dir,
        compute_rescaled=compute_rescaled,
        stitch_images=stitch_images,
        stitch_slats=stitch_slats,
        gradio_url=gradio_url,
        blender_path=blender_path,
    )
