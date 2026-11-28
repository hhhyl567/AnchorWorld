# AnchorWorld

实现 `方法/main.tex` 的两段融合。

## 坐标约定（重要）

TRELLIS-text 的稀疏结构空间是 **z-up**：地面铺在体素轴 (x, y) 上，竖直轴是 z。
2D 窗格 `grid: {w, h}` 因此沿体素 **(x, y)** 滑窗：`grid w → x`、`grid h → y`，
体素 z 固定为一个 64 层窗（世界尺寸 `(Sx, Sy, 64)`）；anchor `position: [w, h]`
与窗格同一坐标系，planar 权重轴为 `(0, 1)`。

高斯解码器（`Gaussian.save_ply` 默认 transform）把模型坐标
`(x, y, z) → PLY (x, -z, y)`，所以融合后的 PLY 场景是 **y-up**：地面在
PLY (x, z) 上，其中 grid h 经 `-iy*stride` 映到 PLY z；竖直的体素 z 映到
PLY y（`flip_y` 再翻转朝向）。渲染器与查看器按 PLY y-up 使用即可，无需改动。

历史缓存/脚本若假设旧布局（窗格沿体素 (x, z)、竖直为 y），需用新代码重新生成。

## 默认：严格 latent Multidiffusion（`fusion_mode=latent`）

1. **Overlapping window latent fusion (Eq.2–3)**  
   共享世界 SS latent（以及共享世界 SLAT SparseTensor）。  
   每一步 rectified-flow：各 64³ 窗（SS 对应 16³ crop）分别预测 velocity，  
   用共享 3D Gaussian 核 \(W\) 写回世界，再 Euler 更新。

   `morphing.window_update` 可选窗间更新方式（预算每点归一化系数
   \(a_j(\mathbf{x})=W_j/\sum_k W_k\)，故 \(\sum_j a_j=1\)）：
   - `jacobi`（默认）：所有窗读同一份世界 latent，一次加权写回。Eq.2–3，x/y 严格对称。
   - `gs_forward`：Gauss–Seidel 光栅序扫描，窗 j 立即把 \(a_j v_j\Delta t\) 写回，后续窗读到最新值。
   - `gs_symmetric`：正扫 \(\Delta t/2\) + 反扫 \(\Delta t/2\)，顺序反转对称、总步长不变，成本 2×。

   2026-09-10 同 seed A/B（5×5 diagonal, OT, overlap）：两种 GS 都**不**改善行向接缝，
   gs_symmetric 与 jacobi 数值近乎相同——窗口融合的不动点与更新顺序无关，褶皱不是扫描顺序问题。

2. **Anchor-guided fusion (Eq.4)**  
   平面锚点 \((\mathbf{a}_k,\mathbf{y}_k)\) 用  
   \(w_k(\mathbf{x})=\mathrm{softmax}_k(-\|\pi(\mathbf{x})-\mathbf{a}_k\|^2/(2\sigma^2))\)  
   在每个位置 / 每个窗 crop 上对 K 个 cond 的 velocity 加权。  
   SS 与 SLAT 均为逐点空间权重（非整窗 one-hot）。

3. **解码**  
   SS：全图卷积解码。  
   SLAT 有三种可对照的解码方式：
   - `decode_mode=voronoi`：解码前按 \(W\) 分配输入 voxel（旧基线；边界上下文不足时可能留缝）。
   - `decode_mode=core_halo`：每个 window 用完整 core+halo 解码，再按输出 Gaussian 的世界坐标只保留 tile core；边界拥有完整 decoder 上下文且没有重复 Gaussian，适合作为省点数/诊断硬边界的 training-free 基线。
   - `decode_mode=overlap`：每个 window 用完整 core+halo 解码，在输出空间做 soft-Voronoi opacity cross-fade。权重在两窗/四窗交汇处构成 partition of unity，世界外边界保持不衰减；`overlap_min_opacity` 会剪掉极低透明度的 ghost Gaussian。当前视觉 A/B 中窄带 overlap 最平滑，推荐用于最终输出。

### Core 与 halo

对 tile span 为 \(L\)、相邻 stride 为 \(S=L(1-r)\) 的重叠窗，内部 tile 的 core 是离该 tile 中心最近的 Voronoi 区域，宽度为 \(S\)；解码输入仍使用完整宽度 \(L\)。每侧额外上下文 halo 宽度为 \((L-S)/2=rL/2\)。例如 `overlap_ratio=0.5` 时，core 宽 `0.5L`，左右各有 `0.25L` halo。

建议先用 `core_halo` 对同一 seed 检查硬边界与重复几何：

```json
{
  "anchorworld": {"overlap_ratio": 0.5},
  "morphing": {
    "decode_mode": "core_halo"
  }
}
```

若使用 soft overlap：

```json
{
  "morphing": {
    "decode_mode": "overlap",
    "overlap_kernel_sigma": 0.03,
    "overlap_min_opacity": 0.01
  }
}
```

`overlap_kernel_sigma` 实际控制 soft-Voronoi 的温度（以 tile span 归一化）；`0.03` 只在 core 分界附近做窄带羽化。增大它会让更多 halo 副本参与渲染，通常更平滑但也更容易出现整窗半透明条带。

`overlap_opacity_mode`（2026-09-10）：
- `multiply`（默认）：每副本不透明度 \(p_j=p\,w_j\)。接缝处两副本（w=0.5）的联合覆盖率 \(1-(1-p/2)^2\approx p-p^2/4\)，对 p≈1 的地形 Gaussian 降到 0.75，形成周期性 opacity 暗谷（x/z 两轴等强）。
- `coverage`：\(p_j=1-(1-p)^{w_j}\)（概率 OR 拆分）。因 soft-Voronoi 权重 partition of unity，副本联合覆盖率恰等于原始 \(p\)，opacity 调制从 ~0.65 降到 ~0.92。但视觉横带反而更强——羽化原本在掩盖接缝处的几何台阶，见下。

### 行向接缝台阶（2026-09-10 诊断）

软 overlap 视觉上的规律横带走两条互相独立的成因，需分开看：

1. **opacity 暗谷**：每条 core 边界都有，x/z 两轴等强（L 形锚点两臂测量一致），来自上述 multiply 羽化。
2. **接缝处 ~2–3‰ tile 的细微表面高度台阶**，产生在 **SLAT/高斯解码**阶段（SS 占据与世界潜变量两轴对称、无 stride 周期；2×2/5×5 四角**完全相同 prompt**、零条件梯度时仍存在），排除条件融合/锚点过渡/更新顺序。注意早期"行接缝比列接缝强 2.4–5.6×"的数字来自基于 bbox/相位搜索的不稳测量；改用精确接缝坐标与渲染俯视图二维频谱后，主要 run 的横带/竖带能量比 H/V≈0.9–1.3（近各向同性），并不存在系统性轴向偏差。横带在纯色（沙漠）区域和对角内容梯度下更显眼，是感知效应。

   即：相邻窗各自解出的表面高度有约 2–3‰ 的未对齐，沿两个平面轴都有、量级相近。下一步候选是统一地面高度 / SLAT 接缝耦合 / 解码后配准，而非改窗口扫描顺序或针对单一轴。

## 兼容：MVP decode 路径（`fusion_mode=decode`）

每窗独立采样 + 解码后 opacity 混合（`bcefc3d` 存档行为）。

## 跑法

```bash
python -m pytest tests/test_anchorworld.py -q

# 严格 3×3 二角（森林↔沙漠）
python -m pipeline.build_anchorworld \
  --config configs/anchorworld_3x3_forest_desert_strict.json \
  --out outputs/anchorworld_3x3_forest_desert_strict
```

## 模块

| 路径 | 职责 |
|------|------|
| `core/anchorworld/window_grid.py` | \(\Omega_j\) 布局 |
| `core/anchorworld/latent_fusion.py` | \(W\)、速度融合、Euler |
| `core/anchorworld/anchor_weights.py` | 连续锚点高斯权重 |
| `core/anchorworld/world_multidiffusion.py` | 严格 Eq.2–4 SS/SLAT 世界采样 |
| `core/anchorworld/spatial_sampler.py` | 旧 MVP 单窗 K-cond 注入 |
| `core/anchorworld/window_morph.py` | MVP 单窗 morph |
| `core/anchorworld/overlap_blend.py` | MVP 重叠窗 PLY 融合 |
| `pipeline/build_anchorworld.py` | CLI |
