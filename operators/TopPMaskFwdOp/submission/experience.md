## 优化原理

TopPMaskFwdOp 是流式 Top-P 采样掩码算子。当前 v13 候选由 `sampling/masks.py` 与 `sampling/radix_reduce.py` 组成，使用基数统计/归约和 SIMD 行块完成阈值搜索与掩码写出；为保持与参考逐位一致，需要多遍扫描词表并做精确权重处理，限制了带宽利用率。

## 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 9 个官方用例：9/9 正确，最大绝对误差均为 0；平均 **MBU 22.377%**（目标 90%，差 67.623 个百分点），MFU 0.164%。代表值：`llama-8b-b1-bfloat16` 16.69 µs / MBU 1.92%，`llama-8b-b256-bfloat16` 233.02 µs / 35.23%，`qwen3-235b-b128-bfloat16` 148.63 µs / 32.71%，`deepseek-v3-b17-bfloat16` 32.14 µs / 17.09%。

## 局限与回退

逐位一致门禁要求多遍全词表扫描，小 batch/短序列用例固定开销也拉低算术平均；本次计时未锁频、宿主机独占未核实。历史轮次未完成 GPU-vs-NPU 持平对比；v13 已是当前基线，未有更高收益候选落地。

## 下一步

等待维护者按 `ascend950-profiler-locked-v1` 复测 9 例。优化上继续评估减少扫描遍数、单遍多信息归约或权重缓存；若 AscendNPU-IR 结构空间不足，再按团队安排转 OpenTileIR 重新验证。
