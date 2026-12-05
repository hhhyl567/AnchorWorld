# SynCity 外部对照输入转换

使用本目录 JSON 作为公开 SynCity 实现的逐 tile prompt。每个 tile 选择欧氏距离最近的 AnchorWorld 锚点 prompt；平局按原锚点顺序。该转换不提供 AnchorWorld 的连续权重、token OT 或初始噪声对应，因此不是相同控制接口。

公开实现：`/root/gpufree-data/Code_base/syncity`，commit `212fbfb`。官方 README 要求至少 48GB NVIDIA GPU、Blender 3.6.19 和需要 Hugging Face 授权的 FLUX.1-dev inpainting server。当前机器为 24GB RTX 4090；在官方依赖与模型服务未满足前，不生成或填写 SynCity 数值，也不以 AnchorWorld 内部模块冒充外部结果。
