# Topo 与规模扩展实验协议

代码：`/root/gpufree-data/StyleMorphWorld`。正式输出只来自本目录 `outputs/`，不使用历史 pilot 数值。所有配置使用 OB（SS token OT、SLAT prediction blending）、25 步、CFG 7.5、相同 decoder 与后处理。anchor 仅使用 city、forest、fields、industrial，不使用雪地或沙漠。

## Topo 组件消融

固定 5×5 世界、四个角点 anchor、`border_pad=32`，概念为 road、river、wall；种子 1201、2302、3403。基础 guide 为 `serpentine_cross_v1.png`，同时覆盖分叉和交叉。

- Full：几何复合、provenance、oneway 两阶段 SLAT。
- No geometric composition：`filaments.mode=mix`，同一 guide 的 SS/SLAT 条件引导，不做几何复合；允许 occupancy 改变。
- No provenance：关闭 `geo.slat_provenance.enabled`，保留 oneway；必须与 Full 使用相同最终 occupancy。
- No feature protection：关闭 `geo.appearance_blend=oneway`，在相同复合 occupancy 上进行单次 SLAT。

No-provenance 和 No-feature-protection 从对应 Full run 硬链接环境及 donor 缓存，但不复用最终 coords、SLAT 或噪声。三类环境的 SS 与 concept/guide 无关，因此同 seed 使用 `assets/env_cache/world_coords_seed*.pt` 中固定的 canonical 真实世界环境；加载时补回 border padding，不把 margin 环境体素带入复合。所有复用在 `cache_reuse.json` 和实际配置中记录。输出级 ringfix/solidify/harmonize 全部关闭，避免掩盖组件影响。

## Topo 扩展布局

Full、seed 1201：环路、两条近距离平行路径、墨迹驱动宽度变化；wall 另测含高塔与低墙段的高度变化。分叉/交叉由组件实验的基础 guide 覆盖。高度变化通过概念 prompt 表达；当前二维 guide 不直接编码高度。

每个 run 保存固定 top/oblique/side 渲染、anchor AC/RS、全图概念 CLIP 诊断、骨架覆盖、断口、端点覆盖、目标/占据连通分量、provenance 分量及高度统计。`continuity` 中的 scene coverage 使用全部环境占据，只作诊断，不能证明概念沿 guide 生成；`concept_continuity` 使用 provenance 概念体素，才是几何复合条件的概念路径覆盖。No-provenance 仅从 matched Full 读取 provenance 做几何评价，不把它用于采样；No-geo 没有概念来源，因此概念覆盖留空，另报 band-growth continuity。`false_connection_count` 只对目标含多个分离分量的布局具有直接解释；连通性指标不等同于最终视觉质量。

## 规模扫描

仅改变扫描变量及必要的 anchor 位置；固定 OB、decoder、25 步和 sigma=40。种子 1201、2302、3403。

1. 固定 3×3 世界（J=9），K=2、3、4；使用嵌套语义组合 city/forest → city/forest/fields → city/forest/fields/industrial。
2. 固定 K=4，世界为 2×2、3×3、4×4、5×5（J=4、9、16、25）；四个 anchor 始终位于角点。

两个扫描共享 grid3/K4 的三个 matched run，不重复运行。记录 AC/RS、总时间、采样峰值显存、占据体素、Gaussian 数和 PLY 大小。不同 K 的 prompt 集合不同，RS 的跨 K 比较只作辅助，主要质量指标为 AC；时间比较也需注意语义组合随 K 改变。

## 验收与存储

每个成功 run 必须先完成渲染和 `metrics/summary.json`，再删除 Gaussian PLY、splat 和逐窗口 mesh；保留配置、原始日志、环境、seed、缓存、PLY 大小/SHA-256、预览和指标。失败时保留 Gaussian 文件。组件 matched 组必须核验 Full/No-provenance/No-feature-protection 的 occupancy 哈希一致，No-geometric-composition 不参与该等式要求。
