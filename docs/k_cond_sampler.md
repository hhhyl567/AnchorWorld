# k_cond_sampler

**File**: `core/k_cond_sampler.py`
**核心贡献**：把 MorphAny3D 的 `inject_sampler_multi_image`（uniform mean）
推广到 **K-cond weighted blending**，是 StyleMorphWorld 唯一的算法新增。

---

## 一句话

在 TRELLIS 的 sampler 每一步 denoise 里，用同一份 `x_t` 跑 **K 次 conditional
model forward**（各带一份 anchor 的 cond），把它们的 noise prediction 按权重加
权求和，再对加权 pred 做 **单次** CFG（`(1+s)·pred - s·neg_pred`）。所有 K
次 forward 共享 `x_t.coords`，避免了稀疏体素模式不对齐（`docs/known_pitfalls.md` #1）。

---

## API

### `stack_conds(cond_list) -> dict`
把 K 个 `pipeline.get_cond` 返回值沿 batch 维拼起来。
- 输入 K 个 `{"cond": [1, T, C], "neg_cond": [1, T, C]}`
- 输出 `{"cond": [K, T, C], "neg_cond": [1, T, C]}`（只保留一份 neg）

### `inject_sampler_k_target(pipeline, sampler_name, weights, apply_cfg=True)` — context manager
在 `with` 块里 monkey-patch 指定 sampler 的 `_inference_model`：
- `pipeline`：TRELLIS `TrellisImageTo3DPipeline` 实例
- `sampler_name`：`"sparse_structure_sampler"` 或 `"slat_sampler"`
- `weights`：长度 K，会内部归一到 sum=1（全 0 时退化 uniform）
- `apply_cfg`：是否做 CFG（默认 True，遵循 sampler 传入的 `cfg_strength` 和 `cfg_interval`）

退出 `with` 自动恢复原 `_inference_model`，即使块内抛异常也保证恢复
（`test_k_cond_sampler.py::test_context_restores_on_error`）。

---

## 数学

设步长 $t$，噪声态 $x_t$，K 个 cond $c_1..c_K$，权重 $w_1..w_K$（$\sum w_i=1$），neg-cond $\bar c$：

$$
\hat\epsilon(x_t, t) = \sum_{i=1}^K w_i \cdot \epsilon_\theta(x_t, t, c_i)
$$

CFG（若 $t \in$ `cfg_interval` 且 `cfg_strength=s>0`）：

$$
\epsilon_{\text{final}} = (1+s)\,\hat\epsilon - s\,\epsilon_\theta(x_t, t, \bar c)
$$

`x_{t-1} = euler_step(x_t, ε_final)` —— **单条演化轨迹**，不是 K 条 SLAT 后
再加权（那会破坏 sparse structure 一致性）。

**关键**：CFG 只算 **一次 uncond forward**（对 `neg_cond`），不是 K 次。这跟
朴素 `for cond_i in conds: independent CFG then average` 相比省 K-1 次
uncond forward。

---

## 为什么 pred-level 而不是 SLAT-level

见 `docs/known_pitfalls.md` #1。简短版：

- TRELLIS SLAT 是 `SparseTensor(coords, feats)`
- 不同 anchor 采样出的 SLAT `coords` 不同 → 直接 `w1·slat1 + w2·slat2` 无定义
- Pred-level blending 保证 K 次 forward 用同一份 `x_t.coords`，稀疏 conv 一致

---

## 实现要点（`_new_inference_model`）

Monkey-patch 目标是 `FlowEulerGuidanceIntervalSampler._inference_model`。
上层 `_get_model_prediction` 用位置参数调：

```python
sampler._inference_model(model, x_t, t, cond, step_idx, **kwargs)
```

`kwargs` 里由 sampler.sample 一路传下来的 `neg_cond`, `cfg_strength`,
`cfg_interval`。我们的 replacement：

1. `assert cond.shape[0] == K`
2. 循环 K 次调 **父类** `FlowEulerSampler._inference_model`（跳过 CFG mixin），
   跳过 $w_i < 10^{-6}$ 的 anchor。加权累加得 `pred`
3. 若 `apply_cfg` 且 `t ∈ cfg_interval` 且 `cfg_strength > 0`，多做一次 uncond
   forward，按 CFG 公式合成

**为什么绕开 CFG mixin**：mixin 会对每个 conditional forward 也算一次 uncond，
共 2K 次 forward。我们只要 1 次 uncond → 手动做 CFG。

---

## 使用示例

```python
from core.k_cond_sampler import inject_sampler_k_target, stack_conds

merged = stack_conds([cache_nw["cond"], cache_ne["cond"], cache_sw["cond"], cache_se["cond"]])
weights = [0.25, 0.25, 0.25, 0.25]

torch.manual_seed(seed)
with inject_sampler_k_target(pipeline, "sparse_structure_sampler", weights):
    coords = pipeline.sample_sparse_structure(merged, 1, {"steps": 25, "cfg_strength": 3.5})
with inject_sampler_k_target(pipeline, "slat_sampler", weights):
    slat = pipeline.sample_slat(merged, coords, {"steps": 25, "cfg_strength": 3.5})
gaussian = pipeline.decode_slat(slat, ["gaussian"])
```

在 `core/multi_target_morphing.py::run_k_target_morphing` 里被完整封装。

---

## 单元测试（`tests/test_k_cond_sampler.py`，15 cases）

覆盖：
- `stack_conds` 形状（K∈{1,2,3,4}）
- weights 归一（含全 0 退化）
- pred-level 等价性：K=2 weight=[1,0] 等价于单 cond
- CFG 语义：`cfg_interval` 内做，外不做；`cfg_strength=0` 跳过
- 上下文恢复：`with` 内抛异常时 `_inference_model` 仍复原
- 采样器隔离：patch `sparse_structure_sampler` 时 `slat_sampler` 未动

跑法：`python -m pytest tests/test_k_cond_sampler.py -v`

---

## 已知边界

| 场景 | 现状 |
|------|------|
| K=1 | 等价于原生单 cond（多一次 dict wrap，overhead 忽略） |
| K > 8 | 未测；VRAM 可能爆（每次 forward 完全独立，不 batch） |
| $\sum w_i \ne 1$ | 内部 renormalize，安全但会 log warning |
| CFG interval 外 | pred 不加权，只用第一次 forward？—— 不，仍加权，只是不做 CFG |
| MCA/TFSA flag=True | **不支持**（见 pitfall #4）。MVP 强制关闭 |

---

## 相关文档

- `docs/known_pitfalls.md` #1：稀疏体素不对齐
- `docs/architecture.md`：整体 K-target 流程
- `core/multi_target_morphing.py`：调用方
