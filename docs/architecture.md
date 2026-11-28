# StyleMorphWorld 系统架构

> 本文档详细说明各模块职责、数据流、关键设计决策。阅读顺序建议：先看 README.md，再看本文。

---

## 1. 顶层数据流

```
┌─────────────┐   ┌─────────────┐   ┌─────────────┐   ┌─────────────┐
│   Config    │─→ │   Anchor    │─→ │  Per-tile   │─→ │   Scene     │
│  (JSON/UI)  │   │ Preparation │   │   Morphing  │   │  Blending   │
└─────────────┘   └─────────────┘   └─────────────┘   └─────────────┘
                        │                  │                 │
                        ▼                  ▼                 ▼
                 anchor_caches       tile_ply files      scene.ply
                 (K entries)         (N tiles)           (final)
                                                              │
                                                              ▼
                                                      ┌─────────────┐
                                                      │   Viewer    │
                                                      │  (splat)    │
                                                      └─────────────┘
```

## 2. 模块依赖图

```
       ┌──────────────────────────────────────────┐
       │              pipeline.build_world         │  ← CLI entry
       └──────────────────────────────────────────┘
              │           │           │           │
              ▼           ▼           ▼           ▼
      anchor_encoder  tile_grid  per_tile_morph  blend_wrapper
              │                       │
              │                       ▼
              │           multi_target_morphing
              │                       │
              │                       ▼
              │              k_cond_sampler ◄── (核心)
              │                       │
              ▼                       ▼
      anchor_generator          [TRELLIS pipeline]
              │                       │
              ▼                       ▼
     [ControlNet annotator]    [MorphAny3D fork]
     [FLUX server]
```

阶层：
- **L0 底层依赖**（Base_code/）：TRELLIS, MorphAny3D fork, SynCity, ControlNet, FLUX
- **L1 采样内核**：`k_cond_sampler`（我们的核心创新）
- **L2 生成单元**：`multi_target_morphing`, `anchor_encoder`, `anchor_generator`, `tile_grid`
- **L3 编排**：`per_tile_morph`, `build_world`, `blend_wrapper`
- **L4 交互**：Viewer, Gradio UI

---

## 3. 关键数据结构

### 3.1 Anchor Config（用户输入）
```python
{
    "id": "nw",                    # 唯一标识
    "position": [0, 0],            # 网格坐标 (x, y)
    "image": "path.png"            # 二选一
     or "prompt": "...",
    "label": "electronic",         # 风格标签
}
```

### 3.2 Anchor Cache（编码后）
```python
{
    "cond": torch.Tensor,          # DINOv2 cond, shape [1, 1370, 1024]
    "slat_init": SparseTensor,     # {coords: [N,4], feats: [N,C]}
    "image": PIL.Image,            # 用于 debug/preview
    "meta": {                      # 元信息
        "seed": 42,
        "label": "electronic",
        "position": [0, 0],
    }
}
```

### 3.3 Tile Weights
```python
np.ndarray shape [H, W, K]  # 每 tile 对 K 个 anchor 的权重
# 例子（3×3 四角）：
weights[0, 0] = [1, 0, 0, 0]        # 左上角 anchor = 100% nw
weights[1, 0] = [0.5, 0, 0.5, 0]    # 上边中 = 50% nw + 50% sw
weights[1, 1] = [0.25, 0.25, 0.25, 0.25]  # 中心 = 均等
```

### 3.4 SLAT (Structured LATent)
```python
SparseTensor(
    coords: [N, 4],   # (batch_idx, x_voxel, y_voxel, z_voxel)
    feats:  [N, C],   # C=8 for TRELLIS-image-large
)
# N 大约 2000-8000 (depends on scene complexity)
# 稀疏 conv 依赖 active voxel set → K-target morph 时 coords 必须一致
```

---

## 4. 核心算法：K-Cond Weighted Sampling

### 4.1 概念
TRELLIS 用 rectified flow 采样：从纯噪声 x_T 沿轨迹演化到干净 SLAT x_0。每步：
```
pred = model(x_t, cond, t)          # noise prediction
x_{t-1} = x_t - step_size * pred    # Euler step
```

### 4.2 单 cond → K cond 泛化
```python
# 原始（单 cond）:
def _inference_model(model, x_t, t, cond):
    return model(x_t, cond, t)

# K-cond 加权:
def _inference_model_k(model, x_t, t, cond_list, weights):
    preds = []
    for cond_i in cond_list:
        preds.append(model(x_t, cond_i, t))    # K 次 forward，同一 x_t
    return sum(w * p for w, p in zip(weights, preds))
```

**CFG 单独跑一次 uncond**：`pred_final = uncond + cfg * (weighted_cond_pred - uncond)`

### 4.3 两阶段实现
TRELLIS 生成分两阶段：
1. **Sparse Structure**：从随机 noise 生成稀疏骨架 coords
2. **SLAT**：在固定 coords 上生成 feats

两阶段都套 K-cond 加权：
```python
with inject_sampler_k_target(pipeline, "sparse_structure_sampler", conds, weights, 25):
    coords = pipeline.sample_sparse_structure(...)

with inject_sampler_k_target(pipeline, "slat_sampler", conds, weights, 25):
    slat = pipeline.sample_slat(coords, ...)
```

**关键**：Sparse Structure 阶段结束后，所有 tile 的 SLAT 都用同一份 coords，
后续 sparse conv 才能正确执行。

---

## 5. 风格调制机制

**不修改 TRELLIS**，全靠 cond embedding 的加权：

```
DINOv2 encode:
    anchor_nw.png → cond_nw  (含 electronic 风格特征)
    anchor_ne.png → cond_ne  (含 anime 风格特征)
    ...

采样每步:
    pred_nw = model(x_t, cond_nw)     ← 用 electronic cond 时，AdaLN 把 x_t 拉向 electronic
    pred_ne = model(x_t, cond_ne)     ← 用 anime cond 时，AdaLN 把 x_t 拉向 anime
    pred_final = 0.5 * pred_nw + 0.5 * pred_ne   ← 结果沿 electronic/anime 中间演化
```

AdaLN-Zero 是 DiT 的经典条件注入模块，TRELLIS 里已经内置（
`Base_code/TRELLIS/trellis/modules/transformer/modulated.py` 和
`Base_code/TRELLIS/trellis/modules/sparse/transformer/modulated.py`），
我们不动它，只在其外层做 pred 加权。

---

## 6. 结构一致性：ControlNet 集成点

场景 morph 有意义的前提是：**4 个 anchor 场景本身有相似结构**（建筑分布、道路走向、
相机视角相近）。否则 morph 就变成"两堆互相无关的多边形叠加"，视觉上很乱。

解决方案：

```
用户提供 1 张结构参考图 (structure_ref.png)
    │
    ▼
ControlNet annotator (MiDaS depth or Canny)
    │
    ▼
depth_map.png  ← 4 个 anchor 都用这一张
    │
    ├─→ FLUX + ControlNet-Depth + prompt "electronic style" → nw.png
    ├─→ FLUX + ControlNet-Depth + prompt "anime style"      → ne.png
    ├─→ FLUX + ControlNet-Depth + prompt "remote-sensing"   → sw.png
    └─→ FLUX + ControlNet-Depth + prompt "medieval"         → se.png

结果：4 张锚点图共享 depth 结构（房屋位置、道路布局），只风格不同
```

若用户直接提供 4 张锚点图，我们相信他们保证了结构一致，跳过 ControlNet。

---

## 7. 场景拼接：复用 SynCity

MorphAny3D 只做物体级 morph，产出单个 3D Gaussian object。我们把每个 tile 的
morph 结果当作一个 tile-scale gaussian，然后交给 SynCity 的 `blend_gaussians.py`：

```python
# SynCity 期待的输入格式:
<out_dir>/
    grid_info.json                      # 全 grid 元信息
    <x>,<y>/                            # 每 tile 一个子目录
        mesh.ply                        # 该 tile 的 3D Gaussian
        tile_info.json                  # 位置、旋转、scale
    ...

# SynCity 处理:
merge_gaussians(
    compute_rescaled=True,              # 归一 tile scale
    stitch_images=False,                # MVP 先关，Phase 1g 打开
    stitch_slats=False,                 # 同上
)
# 输出:
<out_dir>/gaussians_scene.ply           # 最终场景
<out_dir>/gaussians_blended.mp4         # 环绕渲染视频
```

Phase 1g 打开 `stitch_slats=True`：SynCity 会在相邻 tile 边界做 SLAT-level
inpainting（要用 FLUX server），把接缝抹平。

---

## 8. 实时渲染

3DGS 天然实时（60+ fps on any modern GPU）。方案：
- 最终 `.ply` → 用 `slat_utils.ply_to_splat` 转成 `.splat` 格式（antimatter15/splat 定义）
- 打开 `viewer/index.html`，WASM 加载 `.splat`
- WASD + mouse 飞行

Phase 2 streaming：视锥判断 + 后台 worker 异步生成新 tile + tile 缓存
LRU 驱逐（LucidDreamer 思路）。

---

## 9. 训练成本

**全零训练。** 所有模块只做推理：
- FLUX：预训练权重
- ControlNet：预训练权重（Shakker-Labs/FLUX.1-dev-ControlNet-Depth 或 HuggingFace 其他）
- TRELLIS：`microsoft/TRELLIS-image-large` 预训练权重
- MorphAny3D：不修改 TRELLIS 权重，只在推理时加 hook
- DINOv2：`facebookresearch/dinov2` 预训练权重

我们的代码只做 **权重加载 + 推理时的采样 hook + 结果编排**。

---

## 10. 未采用的方案（记录）

- **JEPA**：I-JEPA / V-JEPA 编码器替换 DINOv2 —— 会引入训练成本，且 TRELLIS
  的 AdaLN 是为 DINOv2 shape 定制的。暂不引入。
- **Final SLAT 加权 blending**：见 §4 —— 破坏稀疏 conv，pass。
- **MCA/TFSA 扩到 K**：需要改 attention block 内部，非 training-free 感觉的
  hook。MVP 用 pred-level blending 已足够。
- **自训一个 Style Adapter**：违反 training-free 约束。
- **LucidDreamer 渐进外推**：Phase 2 再考虑。

---

## 11. 目录结构语义

见 README.md §"目录结构"。补充说明：
- `core/` = 全 training-free 逻辑，无副作用（除了写 cache）
- `pipeline/` = 编排层，管 I/O、状态、CLI
- `viewer/` + `ui/` = 前端
- `scripts/` = 单独运行的实验脚本（不是主流程一部分）
- `docs/` = 每次动核心模块必须同步更新的地方
