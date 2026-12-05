# 3×3 主实验的两轮独立 seed 复现

- 完全复用 `../anchorworld_cvpr2027_grid3` 的 12 个 case、2/3/4-anchor 布局、四种语义、sigma=40、代码和采样参数，不修改 anchor 类型。
- 新增两轮独立种子，每轮 3 个 seed、12 个 case、3 个方法，因此每轮 108 run，共 216 run。
- 随机种子由 NumPy PCG64、master seed=20261113 生成，范围为 [1000,9999]，排除已有 seed 且互不重复。前三个组成 round_1，后三个组成 round_2；在生成前固定，不按结果重抽。
- 两轮分别报告 AC、RS、时间、失败数和配对 bootstrap 95% CI；另保留六个新 seed 的合并表。每轮有 36 个 case–seed 配对。
- 每个成功 run 完成三视图、AC/RS 和过渡评价后删除 Gaussian 大文件，保留配置、日志、缓存、元数据、预览和指标。失败时保留 Gaussian 文件排查。
- 本轮是独立种子复现，不与原 V1/V2 的不同世界或 sigma 设置混合报告。
