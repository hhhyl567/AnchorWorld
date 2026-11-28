# StyleMorphWorld

AnchorWorld baseline: overlapping-window sampling with logit decoding. Entry point: `pipeline/build_anchorworld.py`. Interpreter: `/opt/conda/envs/smw/bin/python`.

> Training-free K-style SLAT morphing for tile-based 3D worlds
>
> 缝合 MorphAny3D + TRELLIS + SynCity + ControlNet，做一个"在网格锚点放不同风格场景、中间自动 morph 填充、可实时飞行"的 3D 世界生成 demo。

---

## 一句话说明

在 N×N 的 3D 网格里，用户在部分位置放"风格锚点场景"（电子/动漫/遥感/中世纪），系统在 SLAT 潜空间对剩余位置做 K-target 加权 morph 填充，产出一个统一的 3D Gaussian Splatting 场景，浏览器中 WASD 飞行浏览。

---

## 我们解决的问题

现有工具单独都做不到：

| 工具 | 能做 | 不能做 |
|------|------|--------|
| **TRELLIS** | 单物体 3D 生成 | 场景级、多物体、morph |
| **MorphAny3D** | SLAT 空间物体 morphing / 风格迁移 | 场景级、tile-grid、K>3 目标 |
| **SynCity** | Tile-grid 3D 世界 | 无 SLAT 空间风格插值，tile 独立生成 |
| **ControlNet / DiT / LucidDreamer** | 参考思路（结构控制、AdaLN、渐进外推） | — |

**StyleMorphWorld = 三者缝合 + K-target 扩展 + ControlNet 结构一致**。核心创新点：**pred-level K-cond 加权采样**（避开稀疏体素对齐坑）。

---

## 系统架构（Bird's-eye view）

```
用户输入 (JSON 或 Web UI)
   │
   ├── 4 个锚点位置 (position=(x,y))
   ├── 每个锚点：image / prompt + style_label
   ├── 可选：结构参考图 (control_reference)
   └── 网格尺寸 (3×3, 5×5, ...)
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 1: Anchor Preparation                                       │
│                                                                   │
│  ┌─ image 路径 ────────────────────────────────┐                 │
│  │                                              │                 │
│  │  prompt 路径:                                │                 │
│  │  control_reference ──► ControlNet annotator │                 │
│  │                        (Depth/Canny/HED)     │                 │
│  │                              │               │                 │
│  │                              ▼               │                 │
│  │  prompt + style ──► FLUX + ControlNet ──► anchor_img.png       │
│  │                                              │                 │
│  └─────────────────┬────────────────────────────┘                 │
│                    │                                              │
│                    ▼                                              │
│  anchor_img ──► TRELLIS DINOv2 encode ──► cond tensor + slat_init│
│                                              │                    │
│                                              ▼                    │
│                                    cache_dir/<id>.pt              │
└───────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 2: Tile Weight Computation                                  │
│                                                                   │
│  anchor_positions + grid_shape                                    │
│         │                                                         │
│         ▼                                                         │
│  barycentric / bilinear / softmax_rbf                             │
│         │                                                         │
│         ▼                                                         │
│  weights[H, W, K]  (每 tile 上对 K 个 anchor 的加权，sum=1)      │
└───────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 3: Per-Tile K-Cond Morphing (核心)                          │
│                                                                   │
│  for each tile (x,y):                                             │
│    active_anchors = [a for a in anchors if weight[a] > 1e-3]      │
│    if max(weights) > single_cond_threshold:                       │
│        单 cond 生成（避免风格洗掉）                                │
│    else:                                                          │
│        ┌────────────────────────────────────┐                     │
│        │ inject_sampler_k_target(...)       │                     │
│        │                                    │                     │
│        │ Sparse Structure Stage:            │                     │
│        │   coords = 最高权重 anchor 的 cache │                     │
│        │   K forward pass 加权 → sparse coords│                    │
│        │                                    │                     │
│        │ SLAT Stage:                        │                     │
│        │   固定 coords，denoise feats       │                     │
│        │   K forward pass 加权 → SLAT feats │                     │
│        │                                    │                     │
│        │ Decode:                            │                     │
│        │   SLAT → 3D Gaussians              │                     │
│        └────────────────────────────────────┘                     │
│                                                                   │
│    save <out>/<x>,<y>/mesh.ply                                   │
└───────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 4: Scene Blending (复用 SynCity)                            │
│                                                                   │
│  <out>/<x>,<y>/mesh.ply × N ──► syncity.blend_gaussians.         │
│                                    merge_gaussians                │
│                                    (rescale + translate + combine)│
│                                              │                    │
│                                              ▼                    │
│                              <out>/gaussians_scene.ply           │
└───────────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│ Stage 5: Real-time Viewer                                         │
│                                                                   │
│  gaussians_scene.ply ──► ply_to_splat ──► gaussians_scene.splat  │
│                                              │                    │
│                                              ▼                    │
│                          antimatter15/splat WASM viewer          │
│                          (WASD 飞行，60+ fps)                     │
└───────────────────────────────────────────────────────────────────┘
```

---

## 核心设计：为什么 pred-level blending

**目标**：在 K 个 anchor 之间插值 SLAT。

**直觉方案（错的）**：先每个 anchor 独立采样出完整 SLAT，然后按权重加权：
```
SLAT_final = w1 * SLAT_1 + w2 * SLAT_2 + w3 * SLAT_3 + w4 * SLAT_4
```
**问题**：TRELLIS SLAT 是 SparseTensor(coords, feats)，稀疏卷积依赖 active voxel set。4 个 anchor 的 coords 不同，直接加权无法定义。若强行取 union，后续 sparse conv 会算错。

**我们的方案（对的）**：在采样阶段每步做 K 次 model forward，加权 noise prediction，用同一份 x_t 演化：
```
每步 t:
    for i in 1..K:
        pred_i = model(x_t, cond_i)      # K 次 forward，同一份 x_t
    pred_final = sum(w_i * pred_i)        # 加权融合 pred
    x_{t-1} = euler_step(x_t, pred_final) # 单条演化轨迹
```
**优点**：
1. 所有 K 次 forward 用同一份 `x_t.coords`，稀疏结构一致，不破坏 sparse conv
2. AdaLN-Zero 模块自动接收加权 pred，无需魔改 attention
3. 完全 training-free，就是 MorphAny3D `inject_sampler_multi_image` multidiffusion 分支的加权版

---

## 与参考项目的关系

| 参考项目 | 我们借用什么 | 备注 |
|---------|-------------|------|
| **MorphAny3D** | `slat_interp`, `feature_interp`, `slat_conc` (Build28 移植到 `core/slat_interp`), `run_morphing_cache` 模式, `inject_sampler_multi_image` 模板 | 主路径 pred-level K-cond 是我们扩到 K 的部分; slat_interp 作为 fallback。详见 `docs/morphany3d_integration.md` |
| **TRELLIS** | 整个 pipeline（DINOv2 encode + SLAT sampler + Gaussian decoder），内置 AdaLN-Zero modulated transformer | 底座 |
| **SynCity** | `blend_gaussians.merge_gaussians` (Phase 1g 真接口) + `tile_cutting.find_boundary/find_cuts/z_preserving_crop` (Build28 移植到 `core/tile_cutting`) + tile 目录布局 + FLUX inpainting server | 三条路径共享 grid_info + cuts.json schema, 装完 Blender 后无缝切真接口。详见 `docs/syncity_integration.md` |
| **ControlNet** | `annotator/`（MiDaS depth / Canny / HED / Seg 抽取）保证锚点结构一致 | annotator 独立，FLUX pipeline 需 diffusers ControlNet |
| **DiT** | AdaLN-Zero 条件注入范式（TRELLIS 已内置，不需要搬） | 概念参考 |
| **LucidDreamer** | Depth-guided 渐进外推思路 | Phase 2 streaming 参考 |
| **JEPA** | **暂不引入**（training-free 约束下不划算） | 未来如需一致性打分，用预训练 I-JEPA |

---

## 目录结构

```
StyleMorphWorld/
├── README.md                  ← 你在这
├── setup_env.sh               ← 环境搭建脚本
├── configs/                   ← JSON 配置示例
│   └── 3x3_four_corners.json
├── core/                      ← 核心新模块（training-free 逻辑）
│   ├── _env.py                    sys.path 注入
│   ├── anchor_encoder.py          image → SLAT cache
│   ├── anchor_generator.py        prompt + control → FLUX + ControlNet → image
│   ├── k_cond_sampler.py          K-cond 加权采样注入（★ 核心, pred-level）
│   ├── slat_interp.py             MorphAny3D SLAT 插值 fallback (Build28)
│   ├── tile_cutting.py            SynCity 边界切片 numpy 移植 (Build28)
│   ├── multi_target_morphing.py   K-target morph 两阶段流程
│   ├── tile_grid.py               网格权重计算
│   ├── slat_utils.py              cache I/O, .ply→.splat 转换
│   └── weight_schedules.py        barycentric / RBF 等权重核
├── pipeline/                  ← 编排层
│   ├── build_world.py             主 CLI 入口
│   ├── blend_wrapper.py           调 SynCity merge_gaussians / edge_fade / syncity_cuts
│   ├── tile_boundary.py           每 tile 抽 cuts.json (Build28)
│   └── per_tile_morph.py          单 tile morph 封装
├── viewer/                    ← 实时浏览
│   ├── index.html                 antimatter15/splat WASM viewer
│   └── serve.py                   静态 HTTP 服务
├── ui/                        ← Web UI（Phase 1h）
│   └── app.py                     Gradio 单文件
├── docs/                      ← 每个模块的详细文档
│   ├── architecture.md
│   ├── pipeline.md
│   ├── known_pitfalls.md
│   ├── controlnet_integration.md
│   └── <module_name>.md × N
├── scripts/                   ← 冒烟测试和评估
│   ├── dryrun_dual_target.py      Phase 1a baseline
│   ├── smoke_k_target.py          Phase 1b 验证
│   └── eval_tile_quality.py       质量评估
└── outputs/                   ← gitignored，每次 run 输出
```

---

## 快速上手（部分模块尚未实现）

> 注：文档里出现的 `Base_code/` 即当前仓库里的 `Code_base/`。
> `core/_env.py` 会自动检测两种目录名，兼容旧文档。

```bash
# 1. 环境搭建（约 30 分钟，需要 CUDA 11.8）
cd /home/lionheart/Project/3DGeneration/StyleMorphWorld
bash setup_env.sh

# 2. 启动 FLUX inpainting server（仅 prompt-based anchor 需要）
cd ../Base_code/syncity
./inpainting_server.sh --run &  # 记住输出的 URL

# 3. HuggingFace 登录（首次）
huggingface-cli login

# 4. 准备锚点素材（4 张 512x512 图，或用 prompt）
#    见 configs/3x3_four_corners.json

# 5. 跑 MVP 3×3
cd /home/lionheart/Project/3DGeneration/StyleMorphWorld
python -m pipeline.build_world \
    --config configs/3x3_four_corners.json \
    --out outputs/mvp_run \
    --view

# 6. 浏览器自动打开 http://localhost:8000/index.html
#    加载 outputs/mvp_run/gaussians_scene.splat，WASD 飞行
```

预计运行时间：3×3 = 9 tiles ≈ 15-30 分钟（A6000）

---

## 执行 Roadmap

| Phase | 目标 | 状态 |
|-------|------|------|
| 1a | 干跑 MorphAny3D `example_dual_target_3Dmorphing.py`，记录 baseline | ⏳ 待开始（需 GPU） |
| 1b | 实现 `k_cond_sampler.py` (K=2 复现 dual-target；K=3 blend 3 conds) | ✅ 已实现，单测通过（`tests/test_k_cond_sampler.py`，15 cases，含 K∈{1,2,3,4} + CFG 区间 + 权重归一 + 上下文恢复） |
| 1c | `anchor_encoder` + `tile_grid` + `per_tile_morph`；4 个 edge-mid tiles | ✅ tile_grid + per_tile_morph 已实现并测试；anchor_encoder 5 case fake-pipeline 单测（`test_anchor_encoder.py`）通过；GPU 端到端需 Phase 1a |
| 1d | ControlNet + `anchor_generator`；prompt-based 锚点 | ⏳（依赖 diffusers + FLUX 权重）；架构已实现，见 `docs/controlnet_integration.md` |
| 1e | `build_world.py` 完整 3×3；SynCity blend 拼接 | ✅ blend_wrapper MVP 路径通过单测（`test_blend_wrapper.py`）；`build_world --dry-run` 3 case（`test_dry_run.py`）走完全流程；SynCity path 待 GPU 验证 |
| 1f | Viewer + `--view` flag | ✅ viewer/serve.py + `/asset/` mount，e2e smoke 通过 |
| 1g | 边界 stitching (`stitch_slats=True`) | ⏳（依赖 Blender + FLUX server） |
| 1h | Gradio UI | ✅ 单文件；日志现在流式输出 |
| 2a | 5×5 扩展 | ✅ 骨架就绪（`configs/5x5_dense.json` + dry-run 25 tiles 通过）；GPU 采样待验证 |
| 2b | Streaming：视锥触发按需生成 | ⏳ Phase B |

**当前可跑**：`python -m pytest tests/` → **266 passed** (Build28)。CPU-only 环境下所有
training-free morphing kernel 的数学契约、tile 权重、blend、splat 转换、
viewer HTTP mount、以及 `build_world` 完整编排（--dry-run 模式）都已验证。
Build28 起 SynCity `find_cuts` / `apply_cuts` 与 MorphAny3D `slat_interp` /
`feature_interp` / `k_weighted_features` 都以纯 numpy fallback 层落地并全部
单测覆盖。GPU/权重相关的端到端跑通留给 Phase 1a。

**Dry-run（无 GPU 演示）**：
```bash
python -m pipeline.build_world --config configs/3x3_four_corners.json \
    --out outputs/dry_demo --dry-run
```
产 9 个合成 tile PLY + `gaussians_scene.ply` + `.splat`，浏览器打开
`viewer/index.html` 能看到 3×3 立方体 + 权重混色（3 秒内完成）。

## Blend 路径矩阵（Build28 起）

`pipeline/blend_wrapper.py::run` 支持四条 blend 路径,由 config `blend` 段
的 flag 组合与 `SMW_SYNCITY_STUB` 环境变量共同决定。**推荐路径 = Build28
的 `use_syncity_cuts`,纯 numpy 无外部依赖,seam 处顶部不损失结构。**

| 路径 | flag | 依赖 | Seam 表现 | 何时用 |
|------|------|------|-----------|--------|
| Naive concat | 全 False | 纯 numpy | 硬拼接,边界可见 | MVP / dry-run |
| edge_fade | `edge_fade=True` | 纯 numpy | 双 tile 半透明色带 (Build17-19) | 早期 fallback |
| **SynCity cuts** | **`use_syncity_cuts=True`** | **纯 numpy** | **顶部满不透明, 只裁地面重叠** | **推荐 (Build28)** |
| SynCity 真接口 | `stitch_images/stitch_slats=True`, 无 STUB | Blender 3.6.19 + FLUX server | 完整 rgb inpaint + slat stitch | Phase 1g 就绪 |

四条路径共享同一份 grid schema (`grid_info.json` + `cuts.json` + tile
`tile_info.json`), 装 Blender 后无缝切真接口。详见
[`docs/syncity_integration.md`](docs/syncity_integration.md)。

跑一次对比:
```bash
bash scripts/run_3x3_images.sh          # naive concat baseline
bash scripts/run_3x3_syncity_cuts.sh    # Build28: z-preserving cut
```

---

## SLAT 插值 fallback (Build28)

主路径 K-cond blending 是 pred-level (`core/k_cond_sampler`), 需要 GPU
+ trellis 全栈。Build28 起把 MorphAny3D 的**离线 SLAT tensor 插值**
移植成一份纯 numpy fallback (`core/slat_interp`):

```python
from core.slat_interp import slat_interp, k_weighted_features

# K=2 pairwise (对应 barycentric 边上退化的情况)
result = slat_interp(slat_A, slat_B, alpha=0.5, mapping_mode="order")

# K-way 加权 (linear or 近似 slerp)
out = k_weighted_features([f1, f2, f3, f4], weights=[0.25]*4)
```

用途: 数值对拍、slat_init 混合、单测。详见
[`docs/morphany3d_integration.md`](docs/morphany3d_integration.md)。

---

## 质量监控 & Gallery（Build20–27）

Build20 起把每场景的 morph / seam 指标接进了 gate → baseline delta →
history sparkline → gallery banner → shareable report 五层闭环，每次跑完都能
一眼看是否回归：

```bash
# 1) 跑 eval + 打分（写 outputs/<scene>/eval_report.json）
python scripts/eval_tile_quality.py --scene outputs/3x3_images

# 2) 硬门禁（configs/quality_gates.json）+ Δ vs 当前 baseline
python scripts/check_quality_gates.py \
    --scene outputs/3x3_images \
    --baseline configs/quality_baselines.json      # exit 1 if regress

# 3) 快照 baseline，并把上一份归档进 configs/baseline_history/
python scripts/update_baseline.py --archive --build Build27

# 4) 历史轨迹（CLI，Build24+ 的机制；Build26 加了 sparkline / summary）
python scripts/baseline_trend.py --summary
python scripts/baseline_trend.py --scene 3x3_images --sparkline
python scripts/baseline_trend.py --scene 3x3_images \
    --metric morph_summary.centroid_drift_mean --sparkline

# 5) 重建 gallery：卡片带 gate ✓/⚠/✗ + Δbase chip + inline SVG sparkline，
#    顶部横条 "5 pass · 1 warn · 0 regress" health banner。
python scripts/build_gallery.py --title "StyleMorphWorld Build27"
# → outputs/gallery/index.html + manifest.json (含 summary block)

# 6) 出一份可分享的健康报告（Build27）：markdown 贴 PR / Slack、JSON 给 CI。
python scripts/health_report.py \
    --out outputs/gallery/health.md
python scripts/health_report.py --json \
    --out outputs/gallery/health.json

# 浏览：
python viewer/serve.py --port 8000
# http://localhost:8000/outputs/gallery/index.html
```

- **Gate**（`core/quality_gates.py`）：绝对 pass/warn/fail 门禁，方向由
  `configs/quality_gates.json` 声明；per-scene `_skip_all` 可豁免 fixture 场景。
- **Baseline Δ**（`core/quality_baselines.py`）：`|delta| > max(abs_tol,
  rel_tol*|base|)` → warn；`>regress_mult*tol` → regress。per-metric 与
  per-scene 都能 override（Build22），tol 出处沿到 gallery tooltip（Build23）。
- **History**（`core/baseline_history.py` + `configs/baseline_history/`）：
  `update_baseline.py --archive` 覆盖前归档旧快照，`baseline_trend.py`
  从这里读整段轨迹。Build26 加了 `--sparkline`（unicode block bars）+
  `--summary`（每 snapshot 一行的 scene/metric/pass/skip counters）。
- **Gallery**（`scripts/build_gallery.py`）：每张卡带 gate ✓/⚠/✗、Δbase
  chip、drift/seam Δ/pt-ratio min 三条 inline SVG sparkline（Build25 起,
  Build26 加了 pt-ratio min），页顶横条 health banner 汇总每个 gate + baseline
  桶的场景数并列前 5 名"最坏"场景（`core/health_summary.summarize_manifest`）。
  Build27 起 worst 列表在同一 status 内按 `|rel_delta|` / `|value|` 排序，
  最严重的回归会先出现。banner 也会原样写进 `manifest.json.summary` 便于 CI
  二次消费。
- **Report**（`scripts/health_report.py`，Build27 加）：把 gate rollup + 每桶
  counts + worst 表 + baseline history sparkline + snapshot 时间线拼进一份
  markdown（默认）或 JSON。markdown 直接贴 PR / Slack 就能看，JSON 给 CI
  status check。`--no-history` 只出当次快照；`--sparkline-metric` 可挑单指标。

---

## 硬件 / 环境要求

- **GPU**：至少 24GB VRAM（推荐 48GB A6000/A40 for K=4 并行）
- **CUDA**：11.8（MorphAny3D 兼容性）
- **Python**：3.10
- **系统**：Ubuntu 20.04 / 22.04
- **磁盘**：模型权重 ~30GB (TRELLIS + FLUX + ControlNet)

---

## 已知 Pitfall

见 `docs/known_pitfalls.md`。核心几个：
1. 稀疏体素模式不对齐（已用 pred-level blending 规避）
2. MorphAny3D 是为单物体调的，参数需按场景重调
3. K=4 并行 forward VRAM 会跑到 48GB 上限
4. 风格平均会洗掉高频细节（用 `single_cond_threshold=0.85` 规避）
5. Blender + FLUX + ControlNet 依赖较重，MVP 若全用图像可跳过

---

## 文档索引

- `docs/architecture.md` — 详细架构 + 数据流图
- `docs/pipeline.md` — 端到端 walkthrough（含中间产物）
- `docs/known_pitfalls.md` — 所有已知陷阱和规避方法
- `docs/controlnet_integration.md` — ControlNet 如何保证锚点结构一致
- `docs/syncity_integration.md` — **Build28**: SynCity 边界切片/blend 三路径矩阵
- `docs/morphany3d_integration.md` — **Build28**: MorphAny3D SLAT 插值 fallback
- `docs/anchor_encoder.md`, `docs/k_cond_sampler.md`, ... — 每模块 API + 算法

---

## License

MIT for our overlay code。Base_code/ 里各子项目遵循各自 license（TRELLIS: MIT, MorphAny3D: MIT, SynCity: MIT-like, ControlNet: Apache-2.0, LucidDreamer: CC-BY-NC-SA-4.0）。
