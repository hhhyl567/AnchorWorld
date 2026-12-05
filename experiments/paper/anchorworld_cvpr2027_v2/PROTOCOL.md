# AnchorWorld CVPR 2027：V2 anchor 集合实验协议

本目录是用户于 2026-11-10 确认的第二组 anchor 实验。V2 与 V1 (`../anchorworld_cvpr2027`) 使用不同目录，不能覆盖或混合两者的配置、指标和论文表格。

## 已确认样本与运行条件

- 固定 12 个 case：6 个双锚点、3 个三锚点、3 个四锚点，覆盖 urban、natural、mixed。
- 类型为 city、oldtown、jungle、industrial、forest、village、rock、canyon、fields、swamp；不包含 snow、desert、dunes、sand_flat、salt、ice。
- 每个 case 使用 seed 2025、314、42。主比较 BB、Linear–B、OB 共 108 run；BO、OO 在 seed=2025 上增加 24 run；decoder A–E 共 60 条件；OB cold/warm 成本为 1+5。
- 世界布局、初始噪声、25 积分步、CFG 7.5、时间重缩放 3、64³ 窗口、stride 32、decoder、相机和后处理均与 V1 相同。每组只改变当前研究开关。
- 双/三锚点连接所有锚点对，四锚点连接网格四邻边，每条路径 9 点。AC 使用本地 CLIP ViT-L/14，RS 温度固定为 0.01。
- gallery 预先固定为 12 个 seed=2025 case 加 V2-01–04 的 seed=314，不按质量筛选或重抽。

## 启动与存储

- V2 只有在 V1 的 `experiments/PIPELINE_COMPLETE` 内容确认为 `COMPLETE` 后才启动。若 V1 异常结束且没有完成标记，watcher 必须退出，不得启动 V2。
- 正式生成前对 192 个独立配置全部执行 dry-run；placeholder 输出删除，日志和状态保留。
- 每个成功 run 完成固定三视图、AC/RS 和过渡评价并确认 `metrics/summary.json` 后，删除 Gaussian PLY/Splat 和逐窗口大文件。保留配置、日志、occupancy/SLAT、Gaussian 元数据、PLY 大小/SHA-256、预览和全部评价图片与数值。
- 渲染或评价失败时保留 Gaussian 文件用于排查，不登记为成功。
- 自动指标、配对 bootstrap 95% CI、成本、人工盲评和 SynCity 的证据边界与 V1 相同。没有真实评价者数据时，人工偏好保持 Pending；未满足 SynCity 官方依赖时不生成外部对照数值。

后续任何额外重跑或第三组实验仍需先与用户确认 anchor 类型。
