# SynCity 集成

> 状态: **Build28** 起深度集成 (核心几何切片移植) + Phase 1g 真接口通道
> (SMW_SYNCITY_STUB=1 时降级到本仓库自实现)。
>
> 相关模块: `core/tile_cutting.py`, `pipeline/tile_boundary.py`,
> `pipeline/blend_wrapper.py`

---

## 我们借用 SynCity 的什么

SynCity 是"Blender + FLUX inpainting + TRELLIS"的 tile-grid 世界生成 pipeline。
StyleMorphWorld 不复制它的**生成路径**(我们自己走 K-cond morph),但借用它
两项**后处理契约**:

1. **Tile-空间坐标约定**: 每 tile world span = 1.0, xy-plane 为地面, z-up。
   `blend_gaussians.merge_gaussians` 里用 `translation * [-1, -1, 1]` 拼接的
   代码就依赖这一约定 —— 我们的 `blend_wrapper.run()` 也用同样的 tile_span
   语义(见 `TILE_SPAN_XZ`)。
2. **z-preserving cut**: SynCity `blend_gaussians.load_gaussian_from_tile`
   在拼接前对每 tile 做两步裁剪:
   - `g.crop(x_range=(min_x_z, max_x_z), y_range=(min_y_z, max_y_z))` —
     硬边界: 去掉最外圈冗余 gaussian。
   - `z_preserving_crop(g, x_range=(min_x_rgb, max_x_rgb),
     y_range=(min_y_rgb, max_y_rgb), z_range=(avg_z, 0.5))` —
     顶部保留: rgb_cut 窗口外但 z 在 [avg_z, 0.5] 之间的点仍保留(不裁掉
     建筑物顶部)。
   这两组窗口从 `find_cuts` 里得到, 抽取逻辑是**沿 4 侧扫 bin, 找颜色/高度
   突变**的经典算法 (`Base_code/syncity/tile_cutting.py`)。

---

## Build28 之前 vs 之后

| 阶段 | seam 处理 | 依赖 | 视觉效果 |
|------|-----------|------|----------|
| Build17-27 | `edge_fade` 纯几何 opacity 羽化 | 纯 numpy | seam 处两 tile 都变半透明 → **色带**问题 |
| **Build28** | `use_syncity_cuts=True` (z-preserving cut) | 纯 numpy (移植 SynCity 算法) | seam 处顶部**满不透明**, 只裁掉冗余地面 |
| Phase 1g 真接口 | 真 SynCity `merge_gaussians` (`stitch_images/slats=True`, 不设 `SMW_SYNCITY_STUB`) | Blender 3.6.19 + FLUX inpainting server + trellis | 完整 rgb inpaint + slat stitch |

三条路径共享同一份 `cuts` 数据契约 (`rgb_cut / z_preserving_cut / avg_z`),
所以真 SynCity 装上以后, 只需要把 flag 切过去, `blend_wrapper` 生成的
`grid_info.json + cuts.json` 可以直接喂给 `syncity.blend_gaussians`。

---

## 数据流

```
tile 0             tile 1             tile 2
mesh.ply           mesh.ply           mesh.ply
   │                  │                  │
   ▼ find_cuts        ▼                  ▼
cuts.json          cuts.json          cuts.json
   │                  │                  │
   ├─────────┬────────┴──────────┬───────┤
   │  cuts_index.json (汇总)     │       │
   ▼                              ▼       ▼
apply_cuts (裁 xy 外圈 + 保留顶部结构)
   │
   ▼ translate + concat
gaussians_scene.ply
   │
   ▼ ply_to_splat
gaussians_scene.splat
```

每 tile 落盘 `cuts.json`(schema 与 SynCity 保持一致):

```json
{
  "rgb_cut":          {"min_x": -0.35, "max_x": 0.35, "min_y": -0.35, "max_y": 0.35},
  "z_preserving_cut": {"min_x": -0.42, "max_x": 0.42, "min_y": -0.42, "max_y": 0.42},
  "avg_z":            0.018
}
```

汇总文件 `<out_dir>/cuts_index.json` 记录 `num_bins / rgb_threshold /
z_threshold / apply_inplace` 与每 tile 的 `elapsed_s`, `in_count`。

---

## `core/tile_cutting`: 算法移植

原版 `Base_code/syncity/tile_cutting.py` 用 torch tensor + trellis Gaussian
类。我们抽出 3 个纯 numpy 函数:

- `find_boundary(xyz, rgb, axis, side, num_bins, rgb_threshold, z_threshold)`
  → `(rgb_boundary, z_boundary, ref_max_z)`. 沿一个轴从外向内扫,遇到
  bin 平均色偏离参考色 > `rgb_threshold * max_dist` 时锁定 rgb_boundary,
  bin max_z 超过 "干净边参考 max_z" + z_threshold 时锁定 z_boundary。
- `find_cuts_from_vertex(v, num_bins, rgb_threshold, z_threshold)` → cuts
  dict。4 侧扫 → 汇总。任一 boundary 未检出时用轴 min/max 兜底 (表示"该
  侧不需要裁剪")。
- `apply_cuts(v, cuts)` → 裁剪后的 vertex 数组。等价于:
  ```
  hard_mask = z_preserving_cut(v)               # xy 硬边界
  rgb_mask  = rgb_cut(v)                        # 更紧的 xy 窗口
  top_keep  = (v.z >= avg_z) & (v.z <= 0.5)     # 顶部保留区
  return v[hard_mask & (rgb_mask | top_keep)]
  ```

`ensure_squareness` 也移植了,当前默认走 `aggressive`(相互收敛)模式。

---

## `pipeline/tile_boundary`: 落盘层

```python
from pipeline.tile_boundary import run
result = run("outputs/3x3_images", (3, 3), num_bins=128,
             rgb_threshold=0.5, z_threshold=0.05)
# 每 tile 写 cuts.json + 全局 cuts_index.json
# apply_inplace=True 会把 mesh.ply 原地替换 (备份到 mesh.uncut.ply)
```

CLI: `python -m pipeline.tile_boundary --out outputs/3x3_images`,自动
从目录里 `<x>,<y>` 命名推 (W, H)。

---

## `blend_wrapper`: 消费层

新增 4 个参数, config 里通过 `blend` 段透传:

```json
"blend": {
  "use_syncity_cuts": true,
  "cuts_num_bins": 128,
  "cuts_rgb_threshold": 0.5,
  "cuts_z_threshold": 0.05
}
```

行为矩阵 (opts 都以 config `blend.*` 为准):

| use_syncity_cuts | edge_fade | stitch_* | SMW_SYNCITY_STUB | 实际路径 |
|:-:|:-:|:-:|:-:|---|
| F | F | F | any | MVP naive concat |
| F | T | F | any | edge_fade concat (Build17-19) |
| **T** | F | F | any | **cuts → concat (推荐)** |
| T | T | F | any | cuts → edge_fade → concat (最强, 但 cuts 通常够了) |
| F/T | any | T | 1 | 降级到 edge_fade + cuts (若 T) |
| F/T | any | T | unset | 真 SynCity `merge_gaussians` |

---

## Demo config

`configs/3x3_syncity_cuts.json` 只在 blend 段打开 `use_syncity_cuts`,
其他与 `3x3_images_only.json` 一致 —— 用来对比:

```bash
bash scripts/run_3x3_images.sh          # baseline: naive concat
bash scripts/run_3x3_syncity_cuts.sh    # Build28: 加 z-preserving cut
```

跑完后可用 `scripts/eval_tile_quality.py` 对比 `seam_delta_median`,
预期 Build28 版本更贴近 0(无羽化色带损耗)。

---

## 与 Phase 1g 真接口的关系

三条路径共享**同一 grid_info schema**:

```
<out_dir>/
  <x>,<y>/
    mesh.ply
    cuts.json           <-- Build28 加, SynCity 也吃这个 schema
    tile_info.json      <-- per_tile_morph 已经写, SynCity 兼容
  grid_info.json        <-- blend_wrapper 一直在写
  cuts_index.json       <-- Build28 加, 全局汇总
```

装完 Blender + FLUX inpainting server 后, 只需要把 config 里的
`stitch_images` / `stitch_slats` 换成 `true`, `SMW_SYNCITY_STUB` 环境变量
去掉, `_run_syncity_merge` 会直接调 `syncity.blend_gaussians.
merge_gaussians(prefix=out_dir, ...)`, 它读同一目录布局。

---

## 已知边界情况

- **薄地面 tile** (`z_max - z_min < 4e-2`): `find_boundary` 的
  `valid_mask = z > z.min() + 2e-2` 会把整个地面剥掉。当前实现在这种极端
  情况下会退回 `ax_min/ax_max`(相当于不裁剪),不会崩,但也不会有效果。
  真实 TRELLIS Gaussian 输出的地面通常有 0.02-0.1 的抖动,足以通过。
- **匀色 tile**: `max_dist` 变得极小, `rgb_threshold * max_dist` 阈值
  下沉, 会把所有 bin 都判成"突变"。实际上 SynCity 的匀色 tile 也有同样
  问题, 依赖 z_threshold 兜底。我们不做特殊处理, 保持与上游一致的行为。
- **顶部无内容 tile**: `top_keep` 分支不会救回任何点, 但也不会导致数据
  丢失, 因为 rgb_mask 与 hard_mask 已经覆盖 xy。

---

## 相关模块

- `core/tile_cutting.py` — 纯 numpy 算法
- `pipeline/tile_boundary.py` — CLI + 落盘
- `pipeline/blend_wrapper.py::run(use_syncity_cuts=True)` — 消费层
- `pipeline/blend_wrapper.py::_run_syncity_merge` — 真 SynCity 入口 (Phase 1g)
- `tests/test_tile_cutting.py` — 11 case
- `tests/test_tile_boundary.py` — 5 case
- `tests/test_blend_wrapper_syncity_cuts.py` — 5 case
- `configs/3x3_syncity_cuts.json` — Demo config
- `docs/morphany3d_integration.md` — 姊妹文档 (K-target morph 的深度集成)
