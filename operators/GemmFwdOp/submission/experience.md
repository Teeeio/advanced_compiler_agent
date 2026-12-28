# 优化原理

GemmFwdOp 在 28 个 Cube 核的 950PR 上原先有部分形状按 32 块排布，出现第二波或 22/28 核空闲；同时 `ds-v3-prefill-qkv-a` 走了库路径，tile 排布对 28 核不均衡。候选把 decode-down、m64、m96 三个形状改为按 28 核重新分配 N 向 tile（分别为 28×128×256、28×64×256、27×96×80 并带 32 列尾块），沿用事件双缓冲的 L1/L0 流水线；`ds-v3-prefill-qkv-a` 切回 swizzled persistent，tile 改为 256×176，使 192 个 tile 在 28 核上正好 7 轮并保持行窗蛇形权重复用。

# 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `environment.json` 同一环境和 `development-only-unlocked` 口径（预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集）复测全部 20 个官方用例：20/20 正确性通过。20 例等权平均 MBU 为 **60.791%**，平均逐例耗时 300.90 µs，未达到 90% 目标。

代表性结果：`ds-v3-prefill-mlp-up-bfloat16` 644.71 µs / MBU 14.64%，`ds-v3-prefill-o-proj-bfloat16` 2558.72 µs / MBU 10.45%，`ds-v3-prefill-qkv-a-bfloat16` 349.64 µs / MBU 19.00%，`square-1k-bfloat16` 11.05 µs / MBU 35.58%。与上一候选同口径 3+3 A/B 相比，改动涉及的 `ds-v3-m96-qkv-a-bfloat16` 由 28.57 µs 降到约 24.5 µs（约 −14%），`ds-v3-decode-down-bfloat16` 由 24.37 µs 降到约 23.4 µs，`ds-v3-prefill-qkv-a-bfloat16` 由 353.93 µs 降到约 349.6 µs。

# 局限与回退

该算子 20 个用例包含多种场景：大预填矩阵乘是算力受限，按声明字节与 1.6 TB/s 换算的 MBU 只有约 19%～20%，并不代表计算效率低；小 decode 形状的声明字节很少，固定发射开销使 MBU 更低；`square-1k`、`vit` 等中等形状仍有提升空间，但此前自研 NN 静态流水、手写单 tile 流水、单独调整 tile 和库路由的尝试均未超过现有实现。按当前官方用例等权 MBU 口径，90% 均值目标不可达。计时未锁频，宿主机独占情况未核实；未采用的路由和实现保留在历史记录中，可按原库路径回退。

# 下一步

当前候选保持不追小参数微调，等待后续转入 OpenTileIR 重做或复核；如继续，优先确认能否把算力受限大预填与中小 decode 分开评估，并结合新工具链检查 `square-1k` 与 `vit` 的尾块流水。
