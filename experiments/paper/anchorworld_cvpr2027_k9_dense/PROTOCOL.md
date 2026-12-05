# K9 与 9×9 随机密集锚点 demo

- 代码固定为 `/root/gpufree-data/StyleMorphWorld`，seed=2025。
- K9 使用 5×5 世界和 3×3 锚点布局，锚点位于 x/y=0、2、4；类型为 city、oldtown、industrial、village、forest、rock、canyon、jungle、swamp。BB、Linear–B、OB 三个 matched run 使用与 V1/V2 相同的 sigma=80 和采样参数，连接网格四邻边。
- 9×9 demo 使用 81 个随机连续坐标锚点，OB 单方法。布局 seed=20261112；x/y 在 [0.25,8.75] 均匀采样，最小 pairwise 距离 0.55 格，不把锚点固定于四角。九种语义各出现九次，语义分配与位置均由同一固定随机序列产生。
- 密集 demo 的 sigma=24，原因是锚点密度显著高于原实验；它只作定性扩展，不与 sigma=80 的 K2–4 主实验做数值横比。
- 每个成功 run 完成三视图和 anchor-region AC/RS 后删除 Gaussian PLY/Splat 与逐窗口大文件，保留配置、日志、缓存、元数据和评价图。K9 保存网格邻边过渡；81-anchor demo 不生成全对过渡曲线，其 transition edge list 显式为空。
- K9 图为一行三列方法对比；81-anchor demo 保留随机布局图和实际生成的三视图。单 seed、单 case 不作为统计结论。
