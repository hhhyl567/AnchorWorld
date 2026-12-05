# 3×3 逐 tile AC/RS 语义矩阵

- 评价范围为原 3×3 实验和两轮 seed 复现，共 12 case × 9 seed × 3 方法 = 324 个 matched run。
- 主 Gaussian 文件此前已删除。本轮从每个原 run 保留的同一 world occupancy/SLAT 重解码，不重新采样；解码器仍为 logit_blend + overlap + coverage。评价完成后再次删除 PLY/Splat 和窗口大文件。
- 每个 3×3 世界的九个 tile 分别以 tile 中心设置与主评价相同的固定顶视透视相机，渲染 512×512 图像。每个 tile 对当前 case 的全部 K 个 anchor prompt 计算 CLIP ViT-L/14 余弦相似度。
- AC 矩阵为 9×K 原始相似度矩阵。RS 矩阵在每行跨 K 个 prompt 做温度 tau=0.01 的 softmax，因此每行和为 1。矩阵行顺序为 y=0、1、2，每行内 x=0、1、2。
- 另以欧氏距离最近的 anchor 作为空间参考目标，平局按原 anchor 顺序，计算 tile target AC/RS；该目标仅用于汇总，不改变完整 AC/RS 矩阵。
- 相邻 tile 的 mean absolute AC/RS change 是空间变化诊断，不是单调的“越高越好”质量指标。大片一致区域可能对应稳定单语义，也可能对应过度混合；必须结合 anchor 布局、矩阵和热图判断。
- 对每个 case–method 输出九个 seed 的逐元素均值矩阵和热图。单 tile 数值不作为独立样本用于主实验统计。
