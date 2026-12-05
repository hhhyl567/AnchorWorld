# AnchorWorld 实验执行手册

> 对应正文：`Version/Version3/AnchorWorld_CVPR2027_source/main.tex`。
>
> 代码根目录：`Code/StyleMorphWorld_code_20261031/StyleMorphWorld`。
>
> 本文档记录执行步骤、配置开关和验收要求，不包含未测得的结果。所有 Pending 数值只能在实际测量后填写。

## 0. 实验目标与当前状态

实验依次回答：

1. OT 的特征对应是否优于同位置的条件线性插值？
2. 为什么参考配置采用 SS token OT、SLAT prediction blending？
3. Decoder pooling 与 coverage-preserving opacity 分别解决什么问题？
4. Sketch 模块的几何组合、provenance 和环境特征保护分别起什么作用？
5. 质量变化对应多少时间和显存开销？

当前状态：

- 已有 16 组 matched BB–OB case–seed 配对，共 32 个输出，尚未统一评分。
- 已有 river、wall、road、carpet、flowers 的单 seed 连续结构 pilot；LCC 只是占据连通性诊断，不能代表最终视觉质量。
- 正式外部比较只保留有公开代码的 SynCity；不把 TRELLISWorld、Map2World 列为需要复现运行的对照。
- Gaussian 导出的中心、旋转和尺度一致性问题必须先修复；修复前的渲染不能进入正式评价。

实验优先级：**主比较 > 阶段与 OT 机制 > decoder > 成本 > topo 扩展**。

## 1. 统一运行入口与预检查

### 1.1 进入代码目录

```bash
cd AnchorWorld
```

先激活包含 TRELLIS、PyTorch 和项目依赖的环境。以下命令中的 `python` 都指该环境的解释器。

通用运行接口为：

```bash
python pipeline/build_anchorworld.py \
  --config configs/<run_name>.json \
  --out outputs/<run_name>
```

若配置没有固定 seed，或需要覆盖它：

```bash
python pipeline/build_anchorworld.py \
  --config configs/<run_name>.json \
  --out outputs/<run_name> \
  --seed 2025
```

### 1.2 配置和依赖检查

对每个配置先执行：

```bash
python -m json.tool configs/<run_name>.json > /dev/null
```

再用真实配置做 dry-run，检查窗口、权重和输出路径，不将 dry-run 输出用于评价：

```bash
python pipeline/build_anchorworld.py \
  --config configs/<run_name>.json \
  --out outputs/preflight/<run_name> \
  --dry_run
```

运行与改动模块相关的测试：

```bash
python -m pytest tests/test_ot_cond_fusion.py tests/test_spatial_ot_barycenter.py
python -m pytest tests/test_anchorworld.py tests/test_dense_weight_field.py
python -m pytest tests/test_slat_oneway.py tests/test_surface_channel.py tests/test_topo_assemble.py
```

若上述文件之外的采样或导出代码被修改，再运行：

```bash
python -m pytest tests/
```

### 1.3 每个 run 必须保存的证据

```text
outputs/<run_name>/
├── config.json                 # 实际使用的完整配置
├── gaussians_scene.ply         # 最终场景
├── cache/                      # 条件、坐标或中间状态
└── debug/                      # 权重、方法和诊断信息
```

验收要求：

- 保存原始 stdout/stderr 日志；
- 记录代码版本、GPU、依赖环境和实际 seed；
- 记录崩溃、空场景、显存溢出和人工判定的明显失败；
- 不静默删除失败样本，不把 dry-run 或旧导出混入正式结果。

## 2. 建立唯一实验清单

在运行前建立 `experiments/main_manifest.tsv`，至少包含：

```text
case_id  anchor_count  environment  seed  config  selection
```

执行要求：

1. 固定 12 个 case：6 个双锚点、3 个三锚点、3 个四锚点，覆盖 urban、natural、mixed。
2. 每个 case 固定 3 个 seed，因此每种方法计划评价 36 个 case–seed 对。
3. 为每个 case–seed–method 生成独立配置，建议命名为：

```text
configs/aw_exp_<case>_<method>_seed<seed>.json
```

4. 将 gallery 展示用例与随机评价样本分开标记；若展示精选样例，必须披露选择规则。
5. 同一 matched group 内只允许改变正在研究的融合或解码开关。

公共固定项：prompt、锚点位置、世界尺寸、初始噪声、25 积分步、时间重缩放 \(\zeta=3\)、CFG \(\gamma=7.5\)、\(64^3\) 窗口、平面 stride 32、单垂直层、采样 kernel、decoder、相机、pruning 和后处理。

## 3. 实验一：稀疏锚点主比较

### 3.1 内部方法配置

采用分阶段字段 `ss_cond_fusion` 和 `slat_cond_fusion`：

| 方法 | `ss_cond_fusion` | `slat_cond_fusion` | 用途 |
|---|---|---|---|
| BB | `blend_center` | `blend_center` | 两阶段预测融合基线 |
| Linear–B | `token_linear` | `blend_center` | 隔离 OT 对应的作用 |
| OB | `ot` | `blend_center` | 本文参考配置 |

OB 的 OT 设置应与正文一致：Hungarian、零邻窗耦合、最多 50 次、容差 \(10^{-6}\)。参考配置使用窗口中心权重，不强制锚点位置 one-hot。

### 3.2 批量运行

配置生成并逐一检查后，可运行：

```bash
for cfg in configs/aw_exp_*.json; do
  run=$(basename "$cfg" .json)
  mkdir -p "outputs/exp_main/$run"
  python pipeline/build_anchorworld.py \
    --config "$cfg" \
    --out "outputs/exp_main/$run" \
    2>&1 | tee "outputs/exp_main/$run/run.log"
done
```

该命令要求 `aw_exp_` 前缀只包含本次正式实验配置；历史配置不要放在同一批匹配模式中。

### 3.3 审计并复用已有 BB–OB 输出

逐对检查已有的 16 组输出：

- case、seed、prompt、布局、世界尺寸是否一致；
- BB/OB 之外是否存在额外配置差异；
- 坐标噪声、采样 schedule、decoder 和后处理是否一致；
- 当前导出修复后是否只需重解码，还是必须重新采样。

满足 matched 条件的输出直接进入统一评分；不满足的标记原因并补跑。不得仅因结果较差而重抽 seed。

### 3.4 SynCity 外部对照

公开实现：

```bash
git clone --recurse-submodules https://github.com/paulengstler/syncity.git
```

按其 README 安装并运行。实验要求：

- 从同一锚点语义生成 SynCity 所需 tile prompts；
- 将转换规则和指令文件随结果保存；
- 固定可对应的布局、渲染视角和评价样本；
- 披露无法完全对应的输入能力与运行设置；
- 不把输入转换后的 SynCity 称为与 AnchorWorld 完全相同的控制接口。

## 4. 主评价：自动指标与人工调查

### 4.1 AC：锚点区域 CLIP 相似度

对每个锚点使用固定区域相机。设渲染图为 \(I_k\)，目标 prompt 为 \(p_k\)，计算：

\[
S_k=\frac{f(I_k)^\top g(p_k)}{\|f(I_k)\|_2\|g(p_k)\|_2}.
\]

对该 case–seed 的锚点取均值，再在 case–seed 层面汇总。保存每个锚点的原始分数，不只保存总均值。

### 4.2 Layout：先固定定义，再运行评分

当前正文只写了“跨锚点 prompt 归一化的目标可分性”，尚未固定公式。运行前必须完成：

1. 决定名称是否改为 `Anchor specificity` 或 `Regional specificity`；
2. 固定归一化公式和温度等参数；
3. 明确它只衡量区域语义特异性，不衡量全局几何 layout。

在公式确定前，不生成或填写 Layout 数值。

### 4.3 锚点间过渡

对每个相邻锚点对：

- 在连接路径上均匀取 9 个位置；
- 保存相同相机的完整视图和 transition crops；
- 自动计算每个位置对所有相关 prompt 的相似度曲线；
- 同时检查空白、过度平滑和语义混杂，不能预设理想曲线必须线性。

### 4.4 人工配对评价

三名评价者独立进行随机左右顺序的盲评，允许平局：

- Anchor fidelity：哪个结果更符合锚点内容；
- Transition preference：哪个锚点间过渡更自然；
- Detail preference：哪个结果保留更多有效细节。

以 case–seed 为单位聚合，不能把同一世界的多个视角当成独立样本。若采用胜率，建议明确写为：

\[
\mathrm{Pref}=(W+0.5T)/(W+L+T),
\]

其中 \(W,L,T\) 分别为胜、负和平局数；正文若采用该公式，需要同步补充定义。

### 4.5 统计输出

每组至少保存：

```text
case_id, seed, method, AC, Layout, failure, total_time
```

对 BB–OB、Linear–B–OB 等配对差值报告 95% 置信区间，并同时保留成功与失败案例。

## 5. 实验二：阶段选择与 OT 机制

### 5.1 阶段消融

在固定的 12 个代表性 case–seed 对上比较：

| 方法 | SS | SLAT |
|---|---|---|
| BB | `blend_center` | `blend_center` |
| OB | `ot` | `blend_center` |
| BO | `blend_center` | `ot` |
| OO | `ot` | `ot` |

要求：

- 覆盖二、三、四锚点和不同环境；
- 与主实验共享的 BB/OB 结果可直接复用，不重复运行；
- 检查颜色、细结构和 anchor fidelity 是否分别退化；
- 不用历史单 seed 偏色观察替代正式结论。

Mix–B 仅在 token 拼接和 log-weight attention bias 接口实现并验证后加入，不作为当前必做项。

### 5.2 OT 离线诊断

无需先生成新场景，优先计算：

1. 内容 token 的非 identity assignment 比例；
2. Linear–B 与 OT 条件的相对 Frobenius 差异 \(\Delta Z\)；
3. 相邻窗口 assignment 的变化；
4. 迭代次数、目标值轨迹和 OT 预处理时间；
5. \(K=2\) 时通用 solver 与双锚点闭式解的数值一致性；
6. content-token-only OT，检验 padding 是否主导匹配。

比较相邻窗口排列前必须处理支撑点排列差异；assignment 改变不能单独证明生成质量下降。

## 6. 实验三：Gaussian decoder 消融

### 6.1 固定状态

至少使用 12 个 case–seed 对，缓存同一 occupancy 和同一 SLAT。decoder 比较不得重新采样结构或特征。

### 6.2 五种条件及配置方向

| 条件 | 输出 | 发射 | Opacity | 配置方向 |
|---|---|---|---|---|
| A | Independent | 单份、硬区域归属 | 原始值 | 独立 decoder 单发射路径 |
| B | Independent | Overlap | 线性 | `decode_mode=overlap`，`overlap_opacity_mode=multiply` |
| C | Independent | Overlap | Coverage | `decode_mode=overlap`，`overlap_opacity_mode=coverage` |
| D | Pooled | 单份 | 原始值 | `decode_mode=logit_blend`，`logit_blend_emit=tile` |
| E | Pooled | Overlap | Coverage | `decode_mode=logit_blend`，`logit_blend_emit=overlap`，`overlap_opacity_mode=coverage` |

运行前用日志确认实际 decoder 路径，不能只依据配置名称推断。当前参考 OB 对应 E。

### 6.3 评价与验收

- A vs. D：隔离 pooling；
- B vs. C：隔离 opacity 分配；
- D vs. E：检验池化后重复发射是否仍有收益。

输出相同视角的 RGB、opacity、depth、边界带与内部带；报告边界跳变、细节保留、decoder 时间、发射数量和 pruning 数量。CannyAvg 只能辅助，不能把真实场景边缘都当成接缝。

## 7. 实验四：Sketch-guided 组件

### 7.1 保留现有 pilot 的边界

现有 serpentine、city-to-forest、seed 42 结果只作为组件示例。LCC 不证明目标拓扑保持，也不证明最终渲染连续。

### 7.2 组件消融

在相同环境和 guide 下分别比较：

1. Full module；
2. No geometric composition；
3. No provenance：`geo.slat_provenance.enabled=false`；
4. No feature protection：关闭 `geo.appearance_blend="oneway"`，使用单次 SLAT。

比较外观机制时必须使用同一复合 occupancy 和相同噪声；比较几何组合时才允许 occupancy 改变。

### 7.3 扩展布局

依次增加分叉/交叉、环路、近距离平行路径、明显高度变化和不同宽度。分别测量路径覆盖、端点连通、错误连接和渲染质量，同时保留 predecode occupancy 与最终 render。

## 8. 实验五：成本与规模

### 8.1 每个配置记录

- GPU、软件环境、batching；
- 世界尺寸、\(J\)、\(K\)、占据体素数；
- OT、SS、SLAT、decoder、export 和总时间；
- 一次 cold run 和至少五次 warm run；
- 峰值显存、最终 Gaussian 数和 pruning 数；
- donor 生成和 two-pass SLAT 的额外成本，单独列出。

正文复杂度记录为：dense OT 代价计算 \(O(JKIT^2d)\)，Hungarian assignment 最坏 \(O(JKIT^3)\)。它们不能替代 wall-clock 测量。

计时前让零耦合 OT 路径跳过不起作用的邻窗 assignment，避免把已知冗余计算计入主配置。

### 8.2 两组规模扫描

1. 固定 \(J\)，改变 \(K\)；
2. 固定 \(K\)，改变窗口网格和 \(J\)。

若配置变化会改变生成结果，必须同时记录质量，不能只报告更快或更省显存。

## 9. 16 案例 gallery 与论文写入

### 9.1 图片生成位置

将最终图片放入：

```text
Version/Version3/AnchorWorld_CVPR2027_source/figures/gallery/case01.png
...
Version/Version3/AnchorWorld_CVPR2027_source/figures/gallery/case16.png
```

同步修改：

```text
Version/Version3/AnchorWorld_CVPR2027_source/figures/world_gallery.tex
```

中的每格简短锚点说明。16 个案例的选择规则必须预先声明；精选展示与随机评价分开记录。

### 9.2 正文表格对应关系

- 主表：SynCity、BB、Linear–B、OB；
- 阶段表：BB、OB、BO、OO；
- OT 机制表：非 identity、\(\Delta Z\)、邻窗变化、迭代和 OT 时间；
- Decoder 表：A–E；
- Structure 表：Full 与三个组件消融；
- Cost 表：BB、Linear–B、OB、OB + structure。

只有测量完成后才替换 `--` 和 Pending，并补充定量结论、置信区间及失败案例。

## 10. 推荐执行顺序

### P0：先修复和核验

- [ ] 修复 Gaussian 导出并确认旋转、尺度与中心使用一致变换；
- [ ] 通过相关测试和 dry-run；
- [ ] 建立 12 case × 3 seed manifest；
- [ ] 审计已有 16 组 BB–OB 配对；
- [ ] 固定 Layout 定义、人工问卷、失败判据和统计脚本。

### P1：形成主证据

- [ ] 完成 BB、Linear–B、OB 的 matched 主比较；
- [ ] 完成 SynCity 的公开实现对照及输入转换记录；
- [ ] 在 12 个代表性 case–seed 上完成 BO、OO；
- [ ] 完成 OT 双锚点、padding 和邻窗诊断；
- [ ] 完成同 latent 的 A–E decoder 消融；
- [ ] 测量时间、显存和 Gaussian 数量。

### P2：补充扩展

- [ ] 完成 topo 多布局和组件消融；
- [ ] 完成规模扫描；
- [ ] 可选验证 Mix–B、content-token-only OT 和多 encoder 稳健性；
- [ ] 生成 16 案例 gallery，并用实际结果替换正文 Pending。

## 11. 最小可行闭环

资源有限时，优先完成：

1. BB、Linear–B、OB 的 12 case × 3 seed 主比较；
2. BO、OO 的 12 个代表性 case–seed 阶段分析；
3. 同一 latent 上的 A–E decoder 消融；
4. OT 对应、双锚点和 padding 诊断；
5. 主配置成本、失败记录和 SynCity 对照；
6. 保留 topo 为证据边界清楚的辅助模块，不用 pilot 推断未测量的优势。
