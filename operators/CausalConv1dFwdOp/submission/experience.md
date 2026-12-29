## 优化原理

CausalConv1dFwdOp 是 Ascend 950PR 上面向 Mamba2 prefill 的因果一维卷积前向算子，同时写出 `output` 与 `conv_state`。`mamba/causal_conv.py` 使用 56 个 Vector block 对齐硬件核数，边界 token 与内部 token 拆分处理，主体采用 256-channel 满宽 SIMD（`T.SimdVF`），权重和 bias 在 token tile 开始时常驻寄存器，SiLU 全程在 fp32 向量中完成，仅在写回前做一次窄化。

## 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 5 个官方用例：5/5 正确，`output` 与 `conv_state` 两个输出均检查完整，最大绝对误差 0～4.88e-4；平均 MBU **90.509%**，达到 90% 目标。代表值：`mamba2-2.7b-prefill-4k-bfloat16` 62.14 µs / MBU 88.91%，`mamba2-2.7b-pf4k-nost-bfloat16` 62.46 µs / 88.45%，`mamba2-2.7b-prefill-32k-bfloat16` 479.12 µs / 91.99%，`qwen3-next-pf4k-ragged-float16` 94.05 µs / 89.50%，`qwen3-next-prefill-32k-float16` 716.59 µs / 93.69%。

## 局限与回退

三个 4K 用例仍低于 90%，整体过线依赖两个 32K 用例，平均余量只有 0.51 个百分点；本次未锁频、宿主机独占未核实，因此需要正式锁频复测确认稳定性。历史轮次未完成 GPU-vs-NPU 持平对比；历史上跳过 early State update 等收益不足的改动已回退，未纳入当前候选。

## 下一步

保持当前 Round 15 `b26b7a67` 实现，等待维护者在独占、锁频的 950PR 上按 `ascend950-profiler-locked-v1` 复测 5 例，并核对 `environment.json`、源码指纹与逐例记录。重点确认 4K 用例波动不会使整体 MBU 跌破 90%；若正式复测低于目标，则按 S3 记录卡点。
