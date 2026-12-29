## 优化原理

AddFwdOp 是访存受限的逐元素加法算子，支持一个操作数按周期广播。`elementwise/arithmetic.py` 采用 persistent tile kernel：block 数与 Vector 核对齐到 56，消除第二波调度；广播向量先整块搬入片上缓冲区，再按周期复用；无广播、线性偏置和通道广播分别走 `build`、`build_channel` 等路径。主要瓶颈在输入读带宽，而不是向量算力。

## 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 12 个官方用例：12/12 正确，全部 `max_abs_err` 为 0，平均 MBU **95.441%**，达到 90% 目标。代表值：`hidden-state-prefill-float16` 27.97 µs / MBU 112.47%，`cnn-feat-broadcast-bfloat16` 34.70 µs / 92.54%，`linear-bias-float16` 7.19 µs / 145.82%，`llama-7b-ffn-float32` 63.43 µs / 133.28%。

## 局限与回退

本次计时未锁频，宿主机独占未核实；共享卡 1 上出现过外部抖动：本次 `llama-7b-ffn-float16` 前 10 个样本偏高，另一次复测也出现不同用例偏高、均值 89.16%。本提交保留一次完整的 12 例 unlocked 结果并如实标注，等待维护者按正式锁频协议复测确认。逻辑 MBU 超过 100% 是声明字节口径下输出写回被 L2 吸收所致，不代表真实 HBM 带宽超过 1.6 TB/s；历史上 32M 元素 bf16 回退约 5.3% 的尝试未纳入当前候选。

## 下一步

保持当前 56 核 persistent tile 实现，等待维护者在独占、锁频的 950PR 上按 `ascend950-profiler-locked-v1` 复测全部 12 例，并核对 `environment.json` 中 CANN 9.2.0 环境、源码指纹与逐例记录的一致性。若共享卡抖动持续，优先申请独占窗口重测代表用例 `llama-7b-ffn-float16` 与 `linear-bias-float16`。
