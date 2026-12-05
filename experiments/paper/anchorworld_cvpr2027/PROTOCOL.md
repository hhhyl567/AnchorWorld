# AnchorWorld CVPR 2027 实验协议

本目录是 `EXPERIMENTS.md` 的可复现实验工作区。代码为 `/root/gpufree-data/StyleMorphWorld`；`StyleMorphWorld_Integrated` 仅用于 topo 扩展对比，不与主实验混用。所有正式输出位于本目录 `outputs/`，历史预览和 `preflight/` 不参与评分。

## 样本与匹配

- 固定 12 个 case：6 个双锚点、3 个三锚点、3 个四锚点；seed 为 2025、314、42。
- 主比较为 BB、Linear–B、OB，共 108 个独立 run。BB/OB 阶段消融在 12 个 seed=2025 的代表性 case–seed 上增加 BO、OO。
- 每组只改变当前研究开关。窗口 64³、平面 stride 32、单垂直层、25 积分步、CFG 7.5、时间重缩放 3、解码器与后处理均固定。
- gallery 样本在结果生成前由 `prepare_experiments.py` 固定：12 个 case 的 seed=2025，加 case01–04 的 seed=314。它们仍属于随机评价清单，不按质量重抽或筛选。
- 后续重跑或新增实验必须在生成配置前与用户确认 anchor 类型。`snow` 类及 `desert`、`dunes`、`sand_flat` 类因当前观感不佳默认排除，只有用户明确同意才纳入。当前正在运行的 matched 实验保持固定，不因该偏好修改、筛选或重抽样本。

## 指标定义

### AC：锚点区域 CLIP 相似度

模型为本地 `openai/clip-vit-large-patch14`。每个锚点使用固定顶视区域相机，渲染 512×512 RGB。归一化图像特征与同锚点完整 prompt 的归一化文本特征做余弦相似度。先对同 case–seed 的锚点取均值，再汇总；逐锚点原始值保存在 `metrics/anchor_scores.tsv`。

### RS：区域语义特异性

不生成名称为 Layout 的数值，也不把 RS 解释为全局几何布局。对锚点区域 `i`，令 `s_ij` 为该区域图像与 prompt `j` 的 CLIP 余弦，固定温度 `τ=0.01`：

`RS_i = exp(s_ii/τ) / Σ_j exp(s_ij/τ)`，再对锚点取均值。

同时保存完整相似度矩阵。温度固定在评分前，不针对结果调节。

### 过渡

双/三锚点 case 连接所有锚点对；四锚点 case 连接网格四邻边。在中心连线上均匀取 9 个位置，使用相同顶视相机与区域尺寸。保存完整视图、512×512 transition crop 和对全部相关 prompt 的 CLIP 曲线。曲线用于诊断，不预设理想曲线为线性。

### 失败与人工评价

技术失败包括非零退出、缺少最终 PLY、空场景或渲染内容占比低于 1%。技术失败保留在清单与失败表中，不静默删除。明显视觉失败须由人工盲评标记，不能由 AC/RS 自动推断。

人工问卷采用随机左右顺序、允许平局，三名评价者分别评价 Anchor fidelity、Transition preference、Detail preference。以 case–seed 聚合；偏好为 `(W+0.5T)/(W+L+T)`。没有真实评价者数据时保持 Pending。

## 统计与成本

配对差值为 OB−BB、OB−Linear–B，以及阶段和 decoder 手册规定的配对。95% 区间采用 case–seed 层固定 seed=20261110 的 10,000 次配对 bootstrap。另报技术失败数和有数值的配对数；不把缺失失败样本当作成功。

日志保存原始 stdout/stderr、实际 seed、代码哈希、GPU、依赖和总时间。成本区分 cold/warm，并记录 OT、SS、SLAT、decode/export、高斯数量与 pruning；warm 成本不得以 dry-run 替代。

按用户指定的存储策略，每个成功 run 在固定多视角渲染、AC/RS 与过渡评价完成后，删除 `gaussians_scene.ply`、`.splat` 和逐窗口 `win_*/mesh.ply`。保留完整配置、原始日志、代码/seed/环境记录、PLY 大小与 SHA-256、Gaussian 元数据、occupancy/SLAT 缓存以及全部评价图片和数值。只有确认 `metrics/summary.json` 成功写出后才删除；渲染或评价失败时保留 Gaussian 文件排查。decoder A–E 均从同一保留的 OB occupancy/SLAT 缓存重解码并采用相同清理策略。超时或失败的部分输出移到 `failed_runs/`，并登记在 `experiments/failures.tsv`。

## 当前证据边界

- 正式数值只能来自本目录实际完成的 run。
- OT 离线诊断不证明生成质量提升；邻窗 assignment 比较先处理支撑点排列。
- decoder 消融复用同一 OB occupancy 和 SLAT，不重新采样。
- SynCity 的输入转换及不能完全对应的控制能力须单独披露。
- topo pilot 和 LCC 不作为最终视觉质量或拓扑保持的证据。
