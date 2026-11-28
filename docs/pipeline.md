# End-to-End Pipeline Walkthrough

以一次完整的 3×3 MVP 运行为例，从输入到输出的每一步中间产物。

## 输入

`configs/3x3_four_corners.json`：
```json
{
  "name": "demo_3x3",
  "grid": {"w": 3, "h": 3},
  "control_reference": "assets/structure_ref.png",
  "control_type": "depth",
  "anchors": [
    {"id": "nw", "position": [0,0], "image": "assets/electronic.png", "label": "electronic"},
    {"id": "ne", "position": [2,0], "prompt": "small town, buildings, roads",
     "label": "anime"},
    {"id": "sw", "position": [0,2], "prompt": "small town, buildings, roads",
     "label": "remote-sensing"},
    {"id": "se", "position": [2,2], "image": "assets/medieval.png", "label": "medieval"}
  ],
  "morphing": {
    "sparse_structure_steps": 25,
    "slat_steps": 25,
    "cfg_strength": 3.5,
    "seed": 42,
    "single_cond_threshold": 0.85,
    "flags": {"oc_flag": true, "init_morphing_flag": true}
  },
  "blend": {"rescale": true, "stitch_images": false, "stitch_slats": false},
  "viewer": {"engine": "splat"}
}
```

## 运行命令

```bash
python -m pipeline.build_world \
    --config configs/3x3_four_corners.json \
    --out outputs/mvp_run \
    --view
```

---

## Step-by-step

### Step 1: Load & validate config
`pipeline/build_world.py` 读取 JSON，校验：
- 每个 anchor 有 image 或 prompt（不能都缺）
- position 在 grid 范围内
- id 唯一
- 若有 prompt 类 anchor，检查 FLUX server 可达

若失败，报错退出。

### Step 2: Init TRELLIS pipeline
```python
from trellis.pipelines import TrellisImageTo3DPipeline
pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
pipeline.cuda()
```
显存占用：约 12GB。首次跑会下载权重（~10GB）。

### Step 3: Generate prompt-based anchors (if any)
本 config 里 `ne` 和 `sw` 是 prompt 路径：

```python
depth_map = extract_control_map("assets/structure_ref.png", control_type="depth")
# depth_map.save("outputs/mvp_run/debug/depth_map.png")

ne_img = generate_anchor_image(
    prompt="small town, buildings, roads",
    style_label="anime",
    control_reference=depth_map,
    control_type="depth",
)
# ne_img.save("outputs/mvp_run/anchors/ne.png")

sw_img = generate_anchor_image(
    prompt="small town, buildings, roads",
    style_label="remote-sensing",
    control_reference=depth_map,  # 同一张 depth
    control_type="depth",
)
# sw_img.save("outputs/mvp_run/anchors/sw.png")
```

**关键**：`ne` 和 `sw` 用同一张 depth map，因此它们的结构（房屋分布、道路）几乎完全相同，
只是风格从动漫切成遥感。

产物：
```
outputs/mvp_run/
    anchors/
        ne.png       # 动漫风格
        sw.png       # 遥感风格
    debug/
        depth_map.png
```

### Step 4: Encode all anchors → SLAT cache
```python
anchor_configs = [
    {"id": "nw", "image": "assets/electronic.png", "position": [0,0], "label": "electronic"},
    {"id": "ne", "image": "outputs/mvp_run/anchors/ne.png", "position": [2,0], "label": "anime"},
    {"id": "sw", "image": "outputs/mvp_run/anchors/sw.png", "position": [0,2], "label": "remote-sensing"},
    {"id": "se", "image": "assets/medieval.png", "position": [2,2], "label": "medieval"},
]
caches = encode_anchors_to_cache(pipeline, anchor_configs, cache_dir="outputs/mvp_run/cache/")
```

每个 anchor 内部：
1. `preprocess_image()` → 518×518 tensor
2. `pipeline.get_cond([image])` → DINOv2 feats shape (1, 1370, 1024)
3. 用 TRELLIS 采样一次 sparse structure + SLAT，得到 slat_init（作为 K-target 采样的起点）
4. 保存 `cache/<id>.pt`

产物：
```
outputs/mvp_run/cache/
    nw.pt   # {cond, slat_init, image, meta}
    ne.pt
    sw.pt
    se.pt
```
每个 ~50MB。

### Step 5: Compute tile weights
```python
anchor_positions = {"nw": (0,0), "ne": (2,0), "sw": (0,2), "se": (2,2)}
weights = compute_tile_weights((3, 3), anchor_positions, mode="barycentric")
# shape [3, 3, 4]，最后一维 = [nw, ne, sw, se]
```

结果（每个 tile 的权重）：
```
(0,0) [1.00, 0.00, 0.00, 0.00]   NW anchor
(1,0) [0.50, 0.50, 0.00, 0.00]   NW-NE edge
(2,0) [0.00, 1.00, 0.00, 0.00]   NE anchor
(0,1) [0.50, 0.00, 0.50, 0.00]   NW-SW edge
(1,1) [0.25, 0.25, 0.25, 0.25]   中心 4-way
(2,1) [0.00, 0.50, 0.00, 0.50]   NE-SE edge
(0,2) [0.00, 0.00, 1.00, 0.00]   SW anchor
(1,2) [0.00, 0.00, 0.50, 0.50]   SW-SE edge
(2,2) [0.00, 0.00, 0.00, 1.00]   SE anchor
```

### Step 6: Per-tile morphing loop

顺序：先 anchor（快，1 cond），再 edge-mid（2 cond），最后 center（4 cond）。

**Anchor tile 例子**：`(0,0)`，weights = `[1,0,0,0]`
```python
# max(weights) = 1.0 > 0.85 → 退化为单 cond
result = run_k_target_morphing(
    pipeline, caches,
    anchor_ids=["nw"], weights=[1.0],
    morphing_params={...}, ...
)
# 保存 outputs/mvp_run/0,0/mesh.ply
```

**Edge-mid tile 例子**：`(1,0)`，weights = `[0.5, 0.5, 0, 0]`
```python
# active = [nw, ne]，weights_active = [0.5, 0.5]
with inject_sampler_k_target(pipeline, "sparse_structure_sampler",
                             conds=[caches["nw"]["cond"], caches["ne"]["cond"]],
                             weights=[0.5, 0.5], num_steps=25):
    # 用 nw.slat_init.coords 作为初始骨架
    coords = pipeline.sample_sparse_structure(init_from=caches["nw"]["slat_init"])

with inject_sampler_k_target(pipeline, "slat_sampler",
                             conds=[caches["nw"]["cond"], caches["ne"]["cond"]],
                             weights=[0.5, 0.5], num_steps=25):
    slat = pipeline.sample_slat(coords, ...)

gaussian = pipeline.decode_slat(slat, formats=["gaussian"])
gaussian.save_ply("outputs/mvp_run/1,0/mesh.ply")
```

产出：
- `1,0/mesh.ply`：一个从 electronic 到 anime 半途的场景

**Center tile**：`(1,1)`，weights = `[0.25, 0.25, 0.25, 0.25]`
- 4 conds 全部参与
- max(weights) = 0.25，走 K-cond 路径
- 结果：四风格均匀混合的一块

产物：
```
outputs/mvp_run/
    0,0/mesh.ply    tile_info.json
    1,0/mesh.ply    tile_info.json
    2,0/mesh.ply    tile_info.json
    0,1/mesh.ply    tile_info.json
    1,1/mesh.ply    tile_info.json
    2,1/mesh.ply    tile_info.json
    0,2/mesh.ply    tile_info.json
    1,2/mesh.ply    tile_info.json
    2,2/mesh.ply    tile_info.json
    grid_info.json
```

每个 mesh.ply 约 10-30MB（3D Gaussian 点云）。整个循环耗时约 10-20 分钟。

### Step 7: Blend scene
```python
from pipeline.blend_wrapper import run as blend_run
final_ply = blend_run(
    out_dir="outputs/mvp_run",
    grid_shape=(3, 3),
    compute_rescaled=True,
    stitch_images=False,   # MVP off
    stitch_slats=False,    # MVP off
)
```

SynCity 内部：
1. 加载每 tile 的 .ply
2. 按 `(x-cx, y-cy, 0)` 平移每 tile
3. 合并所有 Gaussians
4. 输出 `outputs/mvp_run/gaussians_scene.ply`（约 50-200MB）

### Step 8: Convert to .splat for viewer
```python
from core.slat_utils import ply_to_splat
ply_to_splat("outputs/mvp_run/gaussians_scene.ply",
             "outputs/mvp_run/gaussians_scene.splat")
```

### Step 9: Launch viewer
```python
# viewer/serve.py 在 8000 端口开静态服务
subprocess.Popen(["python", "viewer/serve.py"])
webbrowser.open(f"http://localhost:8000/index.html?ply=/outputs/mvp_run/gaussians_scene.splat")
```

浏览器打开：
- WASM viewer 加载 .splat
- WASD 移动，鼠标转视角
- 60+ fps

**你会看到**：一片 3×3 的 3D 世界，从左上角 electronic style（霓虹光效）平滑过渡到
右上角 anime style（卡通着色），左下遥感风格（俯瞰卫星质感），右下中世纪（石头砖块）。
中间 tile 是四风格混合的过渡区。

---

## 时间与资源

| Step | 耗时 (A6000 48GB) | VRAM 峰值 |
|------|-------------------|-----------|
| 1-2 (init) | 30s | 12GB |
| 3 (2 FLUX anchors) | 40s (含结构参考图) | 20GB |
| 4 (4 anchors encode) | 3 min | 25GB |
| 5 (weights) | 0.1s | — |
| 6 (9 tile morph) | 12 min | 30GB (K=4 时) |
| 7 (blend) | 30s | 15GB |
| 8 (convert) | 5s | — |
| 9 (viewer) | 即时 | GPU 空闲 |
| **总计** | **~16 min** | 峰值 30GB |

---

## Debug 输出

`build_world.py` 会写多个 debug 产物到 `outputs/mvp_run/debug/`：
- `depth_map.png` — 若走 ControlNet 路径
- `weights_heatmap.png` — 各 tile 的权重可视化
- `per_tile_summary.md` — 每 tile 的 anchor_ids, weights, elapsed
- `run.log` — 完整 stdout/stderr

如果结果不理想，先查 debug 产物。
