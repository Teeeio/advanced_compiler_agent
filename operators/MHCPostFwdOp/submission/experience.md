## 优化原理

MHCPostFwdOp 计算 `out = h_post * x_layer_out + x_res`，实际搬运和计算量都很小，属于极小访存/时延型算子。当前候选为最终生产 `mhc_post.py`（md5 `de36078d9af0b60d8b76a8ee4a7f4c47`），使用二维张量索引和单 kernel 完成逐元素混合，主要开销来自 kernel 启动和固定调度开销。

## 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 3 个官方用例：3/3 正确，最大绝对误差均为 0；平均 **MBU 3.552%**（目标 90%，差 86.448 个百分点），MFU 0.006%。逐例：`hidden-1280` 1.78 µs / MBU 0.81%，`hidden-1920` 1.48 µs / 2.92%，`hidden-2560` 1.66 µs / 6.93%。

## 局限与回退

三个用例耗时均在 1.5～1.8 µs 量级，launch floor 主导，声明字节口径的 MBU 很低，kernel 内可优化空间有限。本次计时未锁频、宿主机独占未核实；此前误用旧版 `mhc_post.py`（md5 `b476a6af`）测得 2.719%，已替换为最终生产版并复测。

## 下一步

等待维护者按 `ascend950-profiler-locked-v1` 复测 3 例。若要进一步提升，优先评估把后处理融合进上下游算子或跨核合并启动，减少 launch 次数；单 kernel 内继续微调预计收益有限。
