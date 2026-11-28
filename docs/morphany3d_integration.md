# MorphAny3D 集成

> 状态: **Build28** 起把 MorphAny3D 的 SLAT-空间插值原语作为 fallback 层
> 落地 (`core/slat_interp`)。
>
> 相关模块: `core/k_cond_sampler.py` (主路径), `core/slat_interp.py`
> (Build28 fallback), `core/multi_target_morphing.py` (编排)

---

## 我们与 MorphAny3D 的关系

MorphAny3D 是"训练自由的物体 3D morph"论文,其核心贡献:

1. **`inject_sampler_multi_image`** — 在 TRELLIS 采样过程中注入 K 次
   forward, 加权 pred, 走同一份 x_t。**我们把这套模板扩到 tile-grid
   场景, 见 `core/k_cond_sampler.py`。**
2. **`slat_interp` / `feature_interp` / `slat_conc`** — 对已采样好的 SLAT
   做 pairwise 线性/slerp 插值 (核心是 coord 空间对齐 + feats 加权)。
   **Build28 起把这几个函数以 numpy-first、可选 torch 的形式移植到
   `core/slat_interp.py`,作为 fallback 层。**
3. **`run_morphing_cache` / `run_morphing`** — 双 target morph 的端到端
   demo。我们借用它的 pipeline 组织方式(cache-first 复用锚点),但没有
   直接复用代码(生成路径要走 K-cond, 不是 pairwise)。

---

## 为什么需要 fallback 层 (`core/slat_interp`)?

主路径的 pred-level K-cond blending (Build2 起) 覆盖了 99% 用例。但有几个
场景仍需要**离线 SLAT 张量插值**:

1. **K=2 数值对拍**: 与 MorphAny3D `example_dual_target_3Dmorphing.py`
   做严格数值对齐时, 需要在采样完成后按 alpha 插值出中间帧序列。
2. **锚点 slat_init 混合**: 想让 morph tile 从 "半 A 半 B" 的 slat_init
   开始噪声, 而不是纯高斯噪声。
3. **稀疏 coords 严重不一致**: 极少数极端场景下 pred-level 的 x_t
   coords 会跨 anchor 出现严重 union 分歧, 此时 fallback 到离线插值更
   稳定。
4. **单测数值验证**: pred-level blending 需要 GPU 才能跑起来; slat_interp
   是纯 tensor 操作, CPU + 随机数就能对齐。

---

## API 速览

```python
from core.slat_interp import (
    slat_interp,        # K=2 pairwise: alpha*A + (1-alpha)*B[indices]
    slat_conc,          # 沿 dim 拼接 A + B (可 unique)
    feature_interp,     # tensor-level: linear or slerp
    k_weighted_features, # K-way 加权 (linear or 近似 slerp 折叠)
    SparseView,         # 轻量 duck-type, 单测顶替 trellis.SparseTensor
)
```

`SparseView` 是一个 `@dataclass(feats, coords)`, 与 `trellis.modules.sparse.
basic.SparseTensor` **在 `feats/coords` 接口上等价**, 单测和 dry-run
可以直接用普通 numpy tensor 顶上。真实 pipeline 里, 若要把 result 喂回
`pipeline.decode_slat`, 需要自己包一层:

```python
from trellis.modules.sparse.basic import SparseTensor
result = slat_interp(a, b, alpha=0.5)
sparse = SparseTensor(feats=result.feats, coords=result.coords)
```

---

## `slat_interp`: pairwise 线性插值的语义

```python
result = alpha * slat1 + (1 - alpha) * slat2[indices]
```

`indices` 由 `mapping_mode` 决定:

| mode | 语义 | 何时用 |
|------|------|--------|
| `order` | 简单 index 对齐, 短的补齐(长的循环填) | 两 anchor 结构接近 (barycentric 边上退化) |
| `cossim` | 按 feature cos-sim argmax 建对 | 风格差异大, 想让**语义**对齐 |
| `eucdist` | 按 coord 空间 argmin 建对 | 想让**几何位置**对齐 |

`interp_mode` 选 `linear` 或 `slerp`。coords 走**四舍五入到 int**——这是
MorphAny3D 的原始设计, 保证 sparse conv lookup 拿到整数索引。`unique=True`
会用行哈希去重, 与 `unique_rows_with_mask` 语义一致。

**注意 α=0 时的行为**: `result.feats == slat2.feats`(因为 indices 是
`arange(n1)` 或循环填), **不是** slat2 原样。这是 MorphAny3D 原版语义,
我们保持一致。

---

## `k_weighted_features`: K-way 加权

pred-level blending 主路径已经涵盖 K-way, 但**离线 tensor 版**也留了一个
简洁 API:

```python
out = k_weighted_features([f1, f2, f3, f4], weights=[0.25]*4, interp_mode="linear")
```

- `linear`: `sum(w_i * f_i)`, 内部先归一化权重, 若 sum 为 0 fall back 到
  等权。
- `slerp`: K-way slerp 严格来说是球面 Fréchet 均值, 需要迭代求解。这里
  用**两两 slerp 折叠**近似 (顺序有影响), 对我们的 4-anchor small K 场景
  够用。

---

## 与 `k_cond_sampler` 的分工

```
     生成阶段 (采样中)                  合成阶段 (采样后)
┌──────────────────────┐             ┌──────────────────────┐
│ k_cond_sampler       │             │ slat_interp          │
│ pred-level blending  │             │ tensor-level linear  │
│ K 次 forward per step│             │ or slerp             │
│ (GPU-only, 主路径)   │             │ (CPU/GPU, fallback)  │
└──────────────────────┘             └──────────────────────┘
        ▲                                     ▲
        │                                     │
   inject_sampler_k_target                slat = alpha * A + (1-a) * B[idx]
   (context manager)                      (直接函数调用)
```

两者不冲突: 主路径生成场景; fallback 用于离线合成 / 单测 / 严格数值对拍。

---

## 未来: MCA / TFSA 扩展 (Phase 2)

MorphAny3D 论文里的另一个组件是 `ss_mca_flag / slat_mca_flag /
ss_tfsa_flag / slat_tfsa_flag` (multi-cross-attention / tri-frame
self-attention), 现有实现只支持 pairwise。要泛化到 K, 需要:

1. 把 MCA 的 K×K attention 加权替换成基于 anchor weight 的 K-partite
   attention (稀疏化, K=4 时约省 6× 计算)。
2. TFSA 也要从 3-frame 扩到 K-frame。

Build2-27 已经**留下所有钩子**: `configs/*.json` 的 `morphing.flags` 都是
kwargs pass-through, 一旦上游给了 K-cond 版本, 直接换 flag 就能用。当前
MVP 里全部 False —— pred-level blending 足够, 主路径下 MCA/TFSA 提升有限。

---

## 相关模块

- `core/k_cond_sampler.py` — pred-level K-cond blending (Build2 主路径)
- `core/multi_target_morphing.py` — K-target 编排 (两阶段 sparse + slat)
- `core/slat_interp.py` — Build28 fallback: pairwise / K-way tensor 插值
- `tests/test_k_cond_sampler.py` — 主路径合约测试 (15 case)
- `tests/test_slat_interp.py` — fallback 层测试 (Build28, 15 case)
- `docs/k_cond_sampler.md` — 主路径算法文档
- `docs/syncity_integration.md` — 姊妹文档 (blend 阶段的深度集成)
