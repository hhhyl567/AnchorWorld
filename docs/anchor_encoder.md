# anchor_encoder

**File**: `core/anchor_encoder.py`
**职责**：把每个 anchor 的图（PIL 或路径）编码成可复用的 **DINOv2 cond
tensor**，可选地跑一次单 cond full pass 得 `slat_init` + `coords` +
`solo.ply`，全部写盘用于跨 run / 跨 tile 复用。

在整个 pipeline 里的位置：

```
(image / prompt→FLUX) ──► anchor_encoder ──► cache_dir/<id>/{cond.pt, meta.json, solo.ply?}
                                                    │
                                                    ▼
                                     per_tile_morph 里被 stack_conds 拿去
```

---

## API

### `encode_anchors_to_cache(pipeline, anchor_configs, cache_dir, seed=42, run_solo=False, solo_formats=("gaussian",), solo_sampler_params=None) -> dict[str, dict]`

- `pipeline`：已 `.cuda()` 的 `TrellisImageTo3DPipeline`
- `anchor_configs`：list，每项
  ```python
  {"id": "nw", "position": [0, 0],
   "image": PIL.Image | "path/to/img.png",
   "label": "electronic"}
  ```
  prompt 类 anchor 应先由 `anchor_generator.generate_anchor_image` 转成
  image 字段。
- `cache_dir`：写盘根目录；每 anchor 一个子目录 `<cache_dir>/<id>/`
- `run_solo`：若 True，为每个 anchor 跑一次单 cond `sample_sparse_structure`
  + `sample_slat` + `decode_slat`，把结果保存为 `solo.ply`；per_tile_morph
  遇到 anchor tile 时直接 copy 这份，省一次采样
- `solo_sampler_params`：dict，覆盖 sparse_structure / slat sampler 参数

返回：
```python
{
  "nw": {"cache_dir": ".../cache/nw",
         "cond": {"cond": Tensor[1,T,C], "neg_cond": Tensor[1,T,C]},
         "coords": Tensor|None,
         "slat_init": Tensor|None,
         "image": PIL.Image,   # preprocess 后（518x518 RGB, white bg）
         "meta": {"id","position","label","seed","run_solo"}},
  ...
}
```

---

## Cache 目录 schema

`<cache_dir>/<anchor_id>/` 下：

| 文件 | 内容 | 何时写 |
|------|------|-------|
| `cond.pt` | `{"cond": Tensor, "neg_cond": Tensor}`（CPU） | 每次 |
| `slat_init.pt` | Tensor `[N, C_in]`（可选） | `run_solo=True` 且 encoder 显式返回 |
| `coords.pt` | Tensor `[N, 4]`（可选） | `run_solo=True` |
| `meta.json` | `{id, position, label, seed, run_solo}` | 每次 |
| `preview.png` | preprocess 后的 PIL 图 | 每次 |
| `solo.ply` | 单 cond full pass 输出的 3DGS | `run_solo=True` |

**跨 run 复用**：第二次同 id + `run_solo=False` 直接 `load_anchor_cache`（见
`core/slat_utils.py`），跳过 `pipeline.get_cond`。这在 `tests/test_anchor_encoder.py::test_encode_reuses_cache_on_second_call` 里覆盖。

---

## Preprocess 契约

- 输入图任意分辨率、任意 mode（RGB/RGBA/L）
- `pipeline.preprocess_image` 会：RGBA → 白背景 RGB；resize 到 518×518；normalize
- DINOv2-L on 518×518 输出 cond shape：`(1, 1370, 1024)`
  - 1370 = 1 (CLS) + 37×37 (patch tokens)
  - 1024 = feature dim

---

## `neg_cond` 单张

`pipeline.get_cond` 返回 neg_cond 通常是 `[B, T, C]`（Rembg 无 batch 意义）。
anchor_encoder 里我们统一切成 `[1, T, C]`：

```python
cond["neg_cond"] = cond["neg_cond"][:1]
```

原因：K-cond sampler 的 CFG 只做一次 uncond forward，不需要 K 份 neg。

---

## 使用示例

```python
from core.anchor_encoder import encode_anchors_to_cache

anchor_configs = [
    {"id": "nw", "position": [0, 0], "image": "assets/electronic.png", "label": "electronic"},
    {"id": "ne", "position": [2, 0], "image": "outputs/mvp/anchors/ne.png", "label": "anime"},
    ...
]
caches = encode_anchors_to_cache(
    pipeline, anchor_configs,
    cache_dir="outputs/mvp/cache",
    seed=42,
    run_solo=True,
    solo_sampler_params={
        "sparse_structure": {"steps": 25, "cfg_strength": 3.5},
        "slat":             {"steps": 25, "cfg_strength": 3.5},
    },
)

# 之后 per_tile_morph 里：
merged = stack_conds([caches[aid]["cond"] for aid in active_ids])
```

---

## 单元测试（`tests/test_anchor_encoder.py`）

5 个 case，均用 fake pipeline（`unittest.mock` + torch tensors），CPU-only：
1. `test_encode_writes_cache_files`：cond.pt / meta.json / preview.png 落盘
2. `test_encode_run_solo_writes_solo_ply`：run_solo=True 触发 sample_* + solo.ply
3. `test_encode_reuses_cache_on_second_call`：第二次调用 cache hit，跳过 `get_cond`
4. `test_encode_rejects_missing_image`：无 image 字段抛 ValueError
5. `test_encode_multi_anchors`：3 anchor 独立 encode

跑法：`python -m pytest tests/test_anchor_encoder.py -v`

---

## 与 MorphAny3D `run_morphing_cache` 的差异

| 维度 | MorphAny3D | 本模块 |
|------|-----------|-------|
| 目标 | 为一对 (src, tar) 各存 `slat_init.pt` | 为 K 个独立 anchor 各存 cond + 可选 solo |
| 参考图 | 每 anchor 需要一个 `ref_img`（另一 anchor 的图） | 不需要 |
| MCA/TFSA flags | 通常开 | 强制关（pitfall #4） |
| Cache 路径 | `<save_path>/cache/` | `<cache_root>/<id>/` |
| 复用 | 只 dual-target 内部复用 | 跨 run、跨 tile 复用 |

---

## 相关文档

- `docs/k_cond_sampler.md`：cond 被送去哪、如何加权
- `docs/pipeline.md` §Step 4：完整流程里的位置
- `core/slat_utils.py::load_anchor_cache`：cache 的读取端
