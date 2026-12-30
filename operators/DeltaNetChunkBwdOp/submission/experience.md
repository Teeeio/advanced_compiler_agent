## 优化原理

DeltaNetChunkBwdOp 的参考语义是对前向 chunk 公式重算后手工反向。OpenTileIR 路线受当前工具链限制，采用 13 个 Triton 向量 kernel 分阶段计算 prepare/fwd_state/attn_ops/chunk_op/dh_walk/梯度链，所有中间量保持 fp32。Stage 4 把状态行提取从 mask+sum 扫描改为直接从全局临时缓冲按行加载，并把 dbeta 的跨行计算改为按连续行点积，减少行/列动态索引和 strided load 开销。

## 实测结果

本地开发验证 9/9 PASS（官方 verify 函数，4/4 输出检查，max_abs_err 0.000244–0.003906）。本地 Stage 4 整算子 Event 最小值：train-2k-bfloat16 17326.94→6646.59 µs，train-2k-float16 9698.53→6708.36 µs，train-8k-bfloat16 31300.87→27486.20 µs，train-16k-bfloat16 62776.43→56839.89 µs，deltanet-1.3b-train-bfloat16 5511.19→4424.79 µs；train-4k-float16 约持平。上述为本地开发口径，尚未按新仓 3/15/1GiB 协议复测。

## 局限与回退

多 kernel 组合用 msopprof 无法稳定还原整算子时长，本地记录使用整算子 Event（warmup 2 次、5 次采样最小值），与单 kernel msopprof 或官方 ProfilerTimer 口径不能直接混算。13 个 kernel 产生额外 launch 与全局临时缓冲，当前未使用 tl.dot Cube 路径；不同 dtype/长度的收益不一致（train-4k-float16 持平），不支持形状仍需回归。Shared card noise 明显，正式成绩待独占或锁频窗口复测。

## 下一步

先用新仓官方 runner 对全部 9 例完成 verify 与 3/15/1GiB 采样，确认相对现有 AscendNPU-IR 实现的真实差距；随后优先验证减少 kernel 数量或引入 Cube 路径的候选，以 train-2k-bfloat16、train-16k-bfloat16 和 deltanet-1.3b-train-bfloat16 作为保留门槛。
