# ControlNet Integration

**Goal**：让多个风格锚点共享 **同一份结构**（房屋分布、道路走向、地形起伏），
只是风格不同。这样 K-cond morph 时中间 tile 有干净的过渡，不会因为结构漂移
造成"两个不同世界硬凑"的鬼影。

**核心思路**：把一张结构参考图抽成 depth / canny / HED map，作为 ControlNet
条件，配合各 anchor 各自的风格 prompt 走 FLUX 出图。所有 anchor 用同一份
control map，得到 structure-locked 但 style-different 的图像。

---

## Pipeline 定位

```
users provides:
    control_reference:      "assets/structure_ref.png"   (RGB 摄影 or 手绘)
    control_type:           "depth" | "canny" | "hed"
    per-anchor prompt:      "small town, buildings, roads"
    per-anchor label:       "electronic" | "anime" | "remote-sensing" | ...
        │
        ▼
build_world._resolve_anchor_images:
    ┌─ extract_control_map(structure_ref, control_type) ──► depth_map.png
    │                                       │
    │                                       ▼
    │  for each prompt anchor:
    │    generate_anchor_image(prompt, style_label, control_reference=depth_map,
    │                          control_type="depth")
    │                                       │
    │                                       ▼
    │                          FLUX + ControlNet-Depth
    │                                       │
    │                                       ▼
    │                              anchors/<id>.png
    └───────────────────────────────────────┘
```

代码入口：`core/anchor_generator.py::generate_anchor_image` +
`extract_control_map`。

---

## 依赖策略

`anchor_generator.py` 分两个 backend，按优先级 fallback：

### 优先：`diffusers` FLUX-ControlNet
- `diffusers>=0.30`
- `black-forest-labs/FLUX.1-dev`（~24GB，需 HF login + 授权）
- `Shakker-Labs/FLUX.1-dev-ControlNet-Depth`（~2GB，社区训）
- bfloat16，需 24GB+ VRAM

### Fallback：`Base_code/ControlNet` + SD1.5
- 依赖轻，Apache-2.0 权重
- 风格 fidelity 差点（SD1.5 vs FLUX）
- 适合"我只想跑通"

### Annotator（抽 depth/canny/hed）
`extract_control_map` 依次尝试：

| control_type | 首选 | Fallback |
|--------------|------|----------|
| `depth` | `Base_code/ControlNet/annotator/midas` (MiDaS v2.1) | `transformers` `LiheYoung/depth-anything-small-hf` |
| `canny` | `Base_code/ControlNet/annotator/canny` | `cv2.Canny` |
| `hed` | `Base_code/ControlNet/annotator/hed` | 无（抛异常） |

**装法**：`bash setup_env.sh` 默认 full 模式装 FLUX + depth-anything；
`--minimal` 只装核心，prompt 类 anchor 不可用。

---

## config schema

```json
{
  "control_reference": "assets/structure_ref.png",
  "control_type": "depth",
  "anchors": [
    {"id": "nw", "position": [0,0], "image": "assets/electronic.png", "label": "electronic"},
    {"id": "ne", "position": [2,0], "prompt": "small town", "label": "anime"},
    {"id": "sw", "position": [0,2], "prompt": "small town", "label": "remote-sensing"},
    {"id": "se", "position": [2,2], "image": "assets/medieval.png", "label": "medieval"}
  ]
}
```

- `control_reference` 相对 config 所在目录解析
- 若 anchor 有 `image` 字段，跳过 ControlNet（用现成图）
- 若只有 `prompt`，走 FLUX-ControlNet；`label` 里的风格词会被 `_build_prompt`
  拼进 full prompt

---

## 风格 label → prompt modifier

`anchor_generator.STYLE_MODIFIERS`：

```python
{
  "electronic":     "electronic style, neon lights, cyberpunk, glowing circuit patterns, high-tech",
  "anime":          "anime style, cel-shaded, vibrant colors, clean line art, studio ghibli aesthetic",
  "remote-sensing": "aerial satellite view, remote sensing imagery, high-resolution top-down, colored terrain",
  "medieval":       "medieval fantasy style, stone brick buildings, wooden roofs, torch-lit, painted illustration",
}
```

未列出的 label 自动拼 `{label} style`。若要加新风格：在这个 dict 里加一行。

Full prompt 拼法：
```
{prompt}, {style_modifier}, top-down isometric view, detailed, coherent scene layout
```

`top-down isometric view` 是必加的 tail，让 anchor 图有 3D 生成期望的顶视角（TRELLIS
偏好的 turntable/isometric 风）。

---

## 采样参数

`generate_anchor_image` 默认：

| 参数 | 值 | 说明 |
|------|----|----|
| `width`, `height` | 512 | 后续 TRELLIS preprocess 会 resize 到 518 |
| `num_steps` | 25 | FLUX 25 步 vs 50 步差异不大 |
| `guidance_scale` | 3.5 | FLUX-dev 推荐范围 |
| `controlnet_conditioning_scale` | 0.6 | 高了结构锁死；低了风格胜出 |
| `seed` | build_world 里 `seed + hash(anchor.id) % 10000` |

**建议**：4 个 anchor 用不同 seed，避免结构完全一致但风格互相"洗"（同 seed
下 FLUX 有时会输出重叠 pattern）。

---

## 已知 pitfall 与规避

### 1. 结构参考图选取
- **好**：清晰俯视，房屋轮廓明显，深度层次分明
- **坏**：低对比度、光影强、有大片空区
- 参考 SynCity 的 `assets/street_ref.png`（我们的 `assets/structure_ref.png`
  可复用它）

### 2. `controlnet_conditioning_scale` 调优
- < 0.4：风格出得好，但结构随意（4 anchor 之间对不齐）
- 0.5–0.7：MVP 推荐区间
- > 0.8：风格被压制，anchor 看起来都很像

### 3. FLUX server 端口冲突
SynCity FLUX inpainting server 用 7860，我们的 UI 也是 Gradio 用 7861。
`anchor_generator` 本身直接调 diffusers，不走 server，不冲突。

### 4. 权重下载
首次运行会拉：
- FLUX.1-dev：约 24GB
- FLUX ControlNet-Depth：约 2GB
- MiDaS or depth-anything：约 100–500MB

建议先 `huggingface-cli login` 并接受 FLUX.1-dev license，否则会 403。

### 5. Depth map 输入判定
`generate_anchor_image` 内部启发：若 3 通道 RGB 且 stddev 差异大（非灰度伪
彩），会先 `extract_control_map` 抽一次；若已是 3 通道相等的灰度图，则直接
用。所以 config 里 `control_reference` 既可以是 RGB 原图也可以是预抽好的
depth map。

---

## 单元测试

暂无 —— 依赖 FLUX 权重 + CUDA，CI 里跳过。GPU 测试计划见
`docs/testing.md` §"GPU-required smoke tests"。

**手动 smoke**：
```bash
python -c "
from core.anchor_generator import generate_anchor_image
from PIL import Image
img = generate_anchor_image(
    prompt='small town, buildings',
    style_label='anime',
    control_reference='assets/structure_ref.png',
    control_type='depth',
    seed=0,
)
img.save('/tmp/anime_anchor.png')
"
```

---

## 与参考项目的差异

| 维度 | ControlNet 原仓库 | SynCity | 本模块 |
|------|------------------|---------|-------|
| 目标 | 单图控制生成 | inpainting | 多风格结构一致锚点 |
| 模型 | SD1.5 + ControlNet | FLUX inpainting | FLUX + FLUX-ControlNet-Depth |
| Prompt 组织 | 用户自己拼 | style-fixed | style_label → modifier dict |
| Cache | 无 | 无 | anchor_generator 只出图，encode 在 anchor_encoder |

---

## 相关文档

- `docs/anchor_encoder.md`：拿到图之后如何编码
- `docs/pipeline.md` §Step 3：完整流程里 anchor 生成的位置
- `docs/known_pitfalls.md` #6, #7：Blender/FLUX 依赖与兼容性
