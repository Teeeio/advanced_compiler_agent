## 优化原理

DeltaNetChunkBwdOp 是 DeltaNet chunked 反向算子，包含 state gradient 递推、WY 表示、前后向矩阵乘和逐块链式合并。当前候选为最终收口生产快照，包含 `deltanet_bwd.py`、`deltanet_bwd_dual.py`、`deltanet_bwd_split.py`、`deltanet_bwd_wide.py`、`deltanet_bwd_fused.py`、`deltanet_forward.py` 和 `deltanet_prepare.py`；64×64 路径做了 S1/S2/S3 优化（B 预取、单 VF 合并、DVN3 等），128×128 wide 路径做了 MD 迁入 S1、MD+K@dS、扁平写回，反向递推段仍存在逐块串行同步链。

## 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 9 个官方用例：9/9 正确，最大绝对误差 ≤ 0.001953；平均 **MBU 24.677%**（目标 90%，差 65.323 个百分点），MFU 7.627%。代表值：`train-2k-float16` 68.29 µs / MBU 23.18%，`train-4k-float16` 122.29 µs / 25.82%，`train-8k-float16` 232.31 µs / 27.15%，`train-16k-float16` 440.66 µs / 28.61%，`deltanet-1.3b-train-bfloat16` 61.30 µs / 15.51%。

## 局限与回退

递推段逐块串行同步链与三段硬边界使带宽利用率仍低；本次计时未锁频、宿主机独占未核实。此前误用旧版 `deltanet_bwd_dual/split/wide` 且缺少 `deltanet_bwd_fused.py`，测得平均 MBU 14.461%；替换为最终生产文件后复测为 24.677%。历史轮次未完成 GPU-vs-NPU 持平对比；Sprint A 的 S2 unroll 等回退尝试未纳入当前候选。

## 下一步

等待维护者按 `ascend950-profiler-locked-v1` 复测 9 例。优化上继续针对 64×64 递推段同步链做流水/分段并行，或进一步处理 128×128 wide 路径；若 AscendNPU-IR 下没有更大杠杆，再与维护者确认是否转 OpenTileIR。
