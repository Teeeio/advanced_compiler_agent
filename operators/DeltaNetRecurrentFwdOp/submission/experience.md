# 优化原理

DeltaNetRecurrent 是逐 timestep 的递推更新，原路径在解码时 kernel 启动和状态搬运开销较高。候选在 `deltanet_decode.py` 中使用 SIMD 向量化：将 q/k 准备移入 SIMD 并共享完整 head 的两半，按 head 数在 half-head 与 full-head 块之间选择（half grid 超过向量核时改 full-head），用向量 FMA 完成状态收缩和更新；对 57～127 个 head 的形状改用流水线持久化网格，减少多个 head 任务的启动与同步暴露。

# 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `environment.json` 同一环境和 `development-only-unlocked` 口径（预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集）复测全部 8 个官方用例：8/8 正确性通过，两个输出均检查。8 例等权平均 MBU 为 **56.756%**，平均逐例耗时 8.74 µs，未达 90% 目标。

代表性结果：`serving-b8-h64-bfloat16` 23.02 µs / MBU 92.54%，`serving-b8-h32-bfloat16` 11.49 µs / MBU 92.65%，`serving-b1-h8-bfloat16` 2.82 µs / MBU 11.82%，`serving-b1-h64-bfloat16` 4.87 µs / MBU 54.67%。与正式基线 9.70% 同口径 3+3 A/B 相比，8 例平均 MBU 9.70%→56.66%，平均延迟 53.15→8.75 µs（约 8.4× 加速）；其中大 batch 已达到 91.4%～94.4%。

# 局限与回退

大 batch 三例已贴近带宽上限（91%～94%），但 b1 的 5 个小形状只有 2.8～5.2 µs，声明字节少、固定启动与流水等待占主导，把 8 例等权平均拉低到 56.7%。此前尝试的其它单 launch、三内核、映射和调度方案均未再获得收益；在当前 AscendNPU-IR 工具链下缺少接近平均 90% 的结构性方案。计时未锁频，宿主机独占情况未核实；候选分支保留 34d5bea9 提交作为可回退版本。

# 下一步

保持 34d5bea9 候选，不再对小 batch 做微调；准备转 OpenTileIR，重点验证能否把多 head 小批量融合成单次发射或降低持久化流水启动开销。
