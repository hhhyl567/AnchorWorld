# 外部方法对照协议

本实验用 Map2World 和 TRELLISWorld 作为额外外部参照，不把它们称为 SynCity 结果。Map2World 使用官方源码 commit `b1880f093142866d35b482d7c0271449eb02982b`；TRELLISWorld 是独立复现，不代表作者官方实现或论文表格复现。

## Matched 输入

沿用 grid3 的 12 个 case、种子 1201/2302/3403 及 city/forest/fields/industrial 四类 anchor，每方法 36 个 run。外部方法使用 3×3×1 文本/分割块；逐 tile 选择最近的 AnchorWorld anchor，平局按原 anchor 顺序。Map2World 使用 192×192 Voronoi 灰度分割图；TRELLISWorld 使用对应的 3×3×1 文本格。输入转换、每个 prompt 和分割图均保存。

外部方法不接受 AnchorWorld 的连续空间权重、token OT 或相同初始噪声，因此这是语义与布局对应的接口转换，不是完全相同的控制接口。seed 一致不意味着噪声一致。

## 运行设置

- Map2World：官方 stage 1、scale level 2、25 步及官方 config 中的 CFG/优化参数；关闭 preset noise 使命令行 seed 生效。使用官方支持的 xformers attention backend。官方 XL 权重固定为 `microsoft/TRELLIS-text-xlarge` commit `e0b00432b8e3a8ecee0df806ab1df9f7281f2be4`，decoder 与 CLIP 使用本机已有官方 TRELLIS/CLIP 权重。当前官方 OneDrive DetailEnhancer 权重因网络连接失败尚未取得，因此方法名明确写为 `map2world_stage1`，不冒充完整两阶段 Map2World。
- TRELLISWorld：独立复现默认基线，25 步、CFG 7.5、stride 8、cosine blending、无重叠 SS decoder；不使用其 SS overlap 改进版作为默认结果。

Map2World 官方源码不修改。外层 wrapper 只解析本地模型路径并保留官方脚本会删除的临时 PLY。

## 统一评价与存储

两种原生 Z-up PLY 使用刚体变换 `(x,y,z)→(x,-z,y)` 转换到统一 Y-up 坐标，四元数同步左乘旋转。使用相同三视角、anchor 区域相机和 CLIP-L/14 计算 AC/RS（RS 温度 0.01）。区域相机按相同的 3×3 世界坐标放置。记录总时间、采样峰值显存、Gaussian 数及技术失败。

成功完成渲染和 `metrics/summary.json` 后删除原生/转换 PLY、分块 PLY、Gaussian PT 和 SPZ；保留配置、日志、latent、预览、PLY SHA-256 和全部指标。技术失败保留 Gaussian 文件。

最终结果应与同 case/seed 的 AnchorWorld BB、Linear–B、OB 一起展示，但正文必须披露 Map2World 当前仅为 stage 1，以及 TRELLISWorld 的独立复现身份。
