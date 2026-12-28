# 优化原理

MoEGroupedGemm 按路由元数据把多个专家的矩阵乘批量执行。候选保留前序的分桶、SIMD 融合尾处理与低精度 gated staging 路径，并进一步做四类改动：一是按 950PR 的 28 个 Cube 核重新规划 N 向分块，ds 预填 up/swiglu 使用更宽的 N tile 和更小 MAD 步长，ds 预填 down 使用 384 列分块，gpt-oss 大形状使用 256/480 列分块，减少每个专家的 A 行重复搬运；二是为 bias_full、swigluoai_full、silu_tail 增加静态 N 尾块分支，尾块只搬有效权重并只写有效输出列；三是把 stacked silu tail 的输出 tile 从 128 扩到 256，使每个专家的 A 搬运次数减半；四是对流式权重搬运加 `NOTALLOC_KEEP`，对 ds 预填 up/down 及 silu tail 的大输出加 `NOTALLOC_PI`，避免数 GB 权重和数百 MB 输出挤掉复用的 A tile。gpt-oss 融合输出实测默认写入更快，保留默认 L2 策略。

# 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `environment.json` 同一环境和 `development-only-unlocked` 口径（预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集）复测全部 17 个官方用例：17/17 正确性通过，`masked` 布局按有效行校验通过（官方 `max_abs_err` 字段为填充哨兵值 3.3895e+38，其余用例最大绝对误差在 8.2e-8～0.25 之间）。17 例等权平均 MBU 为 **95.388%**，平均逐例耗时 4350.41 µs，超过 90% 目标。

逐例代表值：`ds-v3-prefill-mlp-up-bfloat16` 9877.09 µs / MBU 99.79%，`ds-v3-prefill-swiglu-bfloat16` 9815.29 µs / MBU 99.57%，`ds-v3-prefill-down-bfloat16` 5354.81 µs / MBU 94.78%，`gpt-oss-20b-t1024-up-bfloat16` 742.78 µs / MBU 93.33%，`gpt-oss-20b-t1024-down-bfloat16` 393.00 µs / MBU 91.95%，`ds-v3-ep8-masked-bfloat16` 1228.14 µs / MBU 99.15%。与上一候选 3+3 A/B 对照相比，`gpt-oss-20b-t1024-up-bfloat16` 从 892.43 降到 742.78 µs，`gpt-oss-20b-t1024-down-bfloat16` 从 465.47 降到 393.00 µs；17 例平均逐例延迟下降约 6.4%。

# 局限与回退

`qwen3-30b-ep8-decode-bfloat16` 的 MBU 只有 78.06%（40.35 µs），`qwen3-30b-ep8-routed256-bfloat16` 为 87.61%（73.12 µs），`gpt-oss-120b-t4096-down-bfloat16` 为 89.27%（1619.27 µs），是当前低于 90% 的用例。部分 decode 用例（如 `ds-v3-decode-down-bfloat16` 101.85%）的输出较小，写回可留在 L2，声明字节仍全部计入，因此 MBU 略高于 100%，不能解读为真实 HBM 带宽超过 1.6 TB/s。gpt-oss 融合输出加 `NOTALLOC_PI` 的尝试会变慢（如 20b up 743→789 µs），因此只在 ds 预填与 silu tail 开启；A 输入持久化提示、metadata 发射合并也未采用。计时未锁频，宿主机独占情况未核实；若需要回退，共享 `GroupedGemmFwdOp` 的旧路径保持原有默认行为。

# 下一步

保持当前候选实现，等待维护者按正式锁频协议复测 17 例并核对环境与源码指纹。后续优先核查 `qwen3-30b-ep8-decode-bfloat16` 与 `gpt-oss-120b-t4096-down-bfloat16` 这两个低于 90% 的形状，确认是否值得在 OpenTileIR 路线上重做小块解码与 epilogue；否则不再做小参数微调。
