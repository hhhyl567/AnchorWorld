# Known Pitfalls

实现中已识别的陷阱和规避策略。**新增陷阱请务必更新本文件**。

---

## 1. 稀疏体素模式不对齐 ★★★★★（核心风险）

### 问题
TRELLIS 的 SLAT 是 `SparseTensor(coords, feats)`。稀疏卷积依赖 active voxel set。
不同 anchor 生成的 SLAT 有不同 coords（因为场景内容不同），无法直接：
```python
final_slat.feats = w1 * slat1.feats + w2 * slat2.feats  # ✗ coords 不匹配
```

### 规避
**pred-level blending**：在采样每步做 K 次 forward，每次 forward 用同一份 `x_t`
（其 coords 已确定），然后加权 pred。所有 K 次 model call 用同一份稀疏结构。

具体在 `k_cond_sampler.py::inject_sampler_k_target` 里实现。

### 后果如果没规避
- 稀疏 conv 报 index out-of-bound
- 或者更隐蔽：不同 voxel 数量 mismatch 导致某些 conv kernel 输出零
- 或者结果看起来"糊"，因为大量 voxel 是"填 0 + 加权 feats"的混合

---

## 2. MorphAny3D 是为单物体调的 ★★★★

### 问题
MorphAny3D 的默认参数：
- `sparse_structure_steps=12`（TRELLIS 默认）
- `slat_steps=12`
- `cfg_strength=3.0`

这些是为单物体（大象、椅子）在 turntable 视角调的。tile-scale 场景（含建筑、
道路、植被）复杂度高，用默认值会得到糊掉的结果。

### 规避
MVP 默认值改为：
- `sparse_structure_steps=25`
- `slat_steps=25`
- `cfg_strength=3.5`

参考 SynCity 的 `run_trellis` 场景级默认。若 Phase 1a 干跑 baseline 显示 12 步够，
可以降回。

---

## 3. VRAM 上限 ★★★★

### 问题
TRELLIS-image-large + K=4 并行 forward → 4× 激活内存。默认 48GB 卡上勉强。

### 规避
- 48GB：fp16 + K=4 并行 forward（batch dim 拼起来）
- 24GB：`enable_model_cpu_offload()` + K passes 串行（sum in loop）
- 12GB：不支持，抛 OOM

见 `k_cond_sampler.py` 的 batching 策略。

### 观测
用 `torch.cuda.max_memory_allocated()` 打点，每 tile 记录到 `run.log`。

---

## 4. MCA/TFSA 只支持 pairwise ★★★

### 问题
MorphAny3D 的 MCA (Multi-Component Attention) 和 TFSA (Token-wise Feature Sharing
Attention) 是在 attention block 里做的：
```python
attn_out = (1-alpha) * cross_attn(x, src_cond) + alpha * cross_attn(x, tar_cond)
```
只吃 `src_cond` 和 `tar_cond`，K=3 时用 dual_target 通过 hack 塞进去，K>3 完全不支持。

### 规避
MVP **关闭所有 MCA/TFSA flag**（`ss_mca_flag=False`, `slat_mca_flag=False`, ...）。
只依赖 pred-level 加权。

### Phase 2 考虑
把 MCA/TFSA 泛化到 K conds：
```python
attn_out = sum(w_i * cross_attn(x, cond_i) for i in range(K))
```
需要改 `Base_code/MorphAny3D/trellis/modules/*/modulated.py` 的 attention 内层
（不希望改 Base_code，可能要在 monkey-patch layer 做）。

---

## 5. 风格平均洗掉高频细节 ★★★

### 问题
Anime 风格的线稿、Remote-sensing 的颗粒质感是高频信号。cond averaging 会把它们
往中间拉，中心 tile 可能变成"平淡的照片风"。

### 规避
- `single_cond_threshold=0.85`：若某 anchor 权重 > 0.85（即接近某个角），直接跑
  单 cond，不加权。这保护了 anchor 附近的 tile 保留纯风格。
- 中心 tile（均匀 4-cond）确实会 washed out — 这是设计上的 trade-off，可以接受
- Phase 2 可选：中心 tile 跑完 K-cond 后，再跑一次 MorphAny3D style-transfer
  post-pass 向最大权重 anchor 拉一下

---

## 6. Blender / FLUX / ControlNet 依赖 ★★

### 问题
- Blender 3.6.19 需要单独下载解压
- FLUX server 需要 HuggingFace 登录 + FLUX.1-dev 权重（~24GB）
- FLUX + ControlNet-Depth 需要额外权重（~2GB）

### 规避
- 若用户全用 image 类 anchor（不 prompt），可以完全跳过 FLUX/ControlNet/Blender
  依赖。README 明确写清。
- setup_env.sh 里加 flag：`--minimal`（不装 Blender/FLUX），`--full`（全装）

---

## 7. ControlNet + FLUX 兼容性 ★★

### 问题
SynCity 的 FLUX server 只做 inpainting，没有 ControlNet 支持。需要额外装。

### 规避
两个选择：
- **Option A**：切换到 `Shakker-Labs/FLUX.1-dev-ControlNet-Depth`（社区训的
  FLUX ControlNet），需要 `diffusers>=0.30`
- **Option B**：fallback 到 `Base_code/ControlNet` + SD1.5（风格保真度差点，但
  依赖简单）

MVP 选 A，Option B 作为 fallback 记在 `docs/controlnet_integration.md`。

---

## 8. 坐标约定 ★★

### 问题
SynCity 坐标：tile 在 `(x-cx, y-cy, 0)`，Z 向上
TRELLIS Gaussian：Y 向上（gsplat 惯例）
MorphAny3D 视角：物体在原点，绕 Y 旋转

拼接时若坐标系不对，tile 会插到地下 or 侧翻。

### 规避
Phase 1a 干跑 baseline 时用单 tile 做 smoke test：
1. 生成一个 anchor tile
2. 直接扔给 SynCity blend_gaussians（单 tile 也走一遍）
3. 用 viewer 打开，确认朝向对
4. 若不对，在 `blend_wrapper.py` 加一次 rotation matrix

---

## 9. 权重归一 ★

### 问题
`compute_tile_weights` 输出的权重可能有极小值（如 1e-5），若参与采样会浪费一次
forward pass。

### 规避
```python
active = [(i, w) for i, w in enumerate(weights) if w > 1e-3]
if not active:
    active = [(argmax(weights), 1.0)]
w_sum = sum(w for _, w in active)
active_normalized = [(i, w/w_sum) for i, w in active]
```
`per_tile_morph.py` 里必做这一步。

---

## 10. Seed 传播 ★

### 问题
所有 tile 用同一个 seed，采样出来的初始噪声完全一样。虽然 cond 不同结果会不同，
但相邻 tile 可能有诡异的相似结构（比如同一处的路灯高度一致）。

### 规避
每 tile 用 `seed + x*100 + y` 作为 sampling seed。

---

## 11. tile_info.json schema 需与 SynCity 严格一致 ★

### 问题
SynCity 的 `merge_gaussians` 期待 `tile_info.json` 有特定字段。我们的 `per_tile_morph`
生成的 json 若字段不对，blend 会失败。

### 规避
1. Phase 1e 实现 `per_tile_morph.py` 时，先跑一次 SynCity 完整流程，把它生成的
   `tile_info.json` 保存下来当模板
2. 我们的 tile_info.json 严格 mirror 该模板
3. 用 `pipeline/blend_wrapper.py` 里加一个 schema validator

具体字段见 `Base_code/syncity/blend_gaussians.py` 里 `merge_gaussians` 加载逻辑。

---

## 12. FLUX server 端口冲突 ★

### 问题
默认端口 7860 可能被 Gradio 其他应用占用（我们的 UI 也是 Gradio）。

### 规避
FLUX server 用 7860，我们的 Gradio UI 用 7861。或者 UI 里给出端口配置。

---

## 更新日志

| 日期 | 变更 |
|------|------|
| 初版 | 12 个陷阱识别，未验证 |
