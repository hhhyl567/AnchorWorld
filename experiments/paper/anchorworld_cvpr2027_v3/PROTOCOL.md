# V3：3×3 主实验的新一批 seed

- V3 完全复用 `../anchorworld_cvpr2027_grid3` 的 12 个 case、6/3/3 个 2/3/4-anchor 布局、city/forest/fields/industrial 四种语义、3×3 世界、sigma=40、代码和采样参数。
- 仅更换为一批 3 个新 seed；BB、Linear–B、OB 共 108 个 matched run。
- 新 seed 延续两轮复现实验所用的 NumPy PCG64 随机序列，master seed=20261113，取第 7–9 个不重复且排除早期 seed 的随机整数；在生成前固定，不按结果重抽。
- 当前逐 tile AC/RS 矩阵流水线完整写出 `TILE_SEMANTICS_COMPLETE` 后才启动 V3；前序异常结束时不得自动启动。
- V3 执行 108 配置 dry-run、逐 run 三视图、anchor-region AC/RS、过渡评价、matched 审计、主表和配对 95% CI、gallery 与三方法对比图。
- 成功 run 评价后删除 Gaussian 大文件，保留配置、日志、缓存、元数据、预览和指标；失败时保留 Gaussian 文件排查。
