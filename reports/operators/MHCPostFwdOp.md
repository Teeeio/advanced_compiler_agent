# MHCPostFwdOp

[项目进度](../README.md) · [提交材料 b3503af7](https://github.com/Teeeio/advanced_compiler_agent/tree/b3503af79b86fded46a2b254b4f58145473b293d/operators/MHCPostFwdOp/submission) · 2026-12-29

[![MHCPostFwdOp · MBU 与用例覆盖](../versions/MHCPostFwdOp/b3503af79b86fded46a2b254b4f58145473b293d.svg)](../versions/MHCPostFwdOp/b3503af79b86fded46a2b254b4f58145473b293d.svg)

**自动摘录**　本轮　S3 性能优化（开发口径）：3/3 正确且已测，max_abs_err 均为 0；平均 MBU 3.552%… · 下一步　保持当前最终生产实现并记录极小流量/launch floor 瓶颈；后续评估跨核融合、形状特化或转…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 guoyihua · AscendNPU-IR

**本轮验证**　共 3 例，正确性通过 3 例。

**平均 MBU 3.552%**，距 90% 目标还差 86.448 个百分点。

已测 3 例中，0 例的 MBU 达到 90%。最低的两例依次为 `hidden-1280`（0.809%）、`hidden-1920`（2.918%）。

**下一步**　保持当前最终生产实现并记录极小流量/launch floor 瓶颈；后续评估跨核融合、形状特化或转 OpenTileIR，等待正式锁频协议复测。

**提交说明**　S3 性能优化（开发口径）：3/3 正确且已测，max_abs_err 均为 0；平均 MBU 3.552%、MFU 0.006%，距 MBU 90% 目标差 86.448 个百分点。已更新为最终生产 mhc_post.py（md5 de36078d）。

[本路线历史最佳 3.552%](https://github.com/Teeeio/advanced_compiler_agent/commit/b3503af79b86fded46a2b254b4f58145473b293d)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 3/3 · MBU 3.552%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `hidden-1280` | h_post 1×4 float32 · x_layer_out 1×1280 bfloat16 · x_out 1×5120 bfloat16 · x_res 1×5120 bfloat16 | 0 | guoyihua | 1.781 | 0.809% | -89.191 |
| `hidden-1920` | h_post 2×4 float32 · x_layer_out 2×1920 bfloat16 · x_out 2×7680 bfloat16 · x_res 2×7680 bfloat16 | 0 | guoyihua | 1.481 | 2.918% | -87.082 |
| `hidden-2560` | h_post 4×4 float32 · x_layer_out 4×2560 bfloat16 · x_out 4×10240 bfloat16 · x_res 4×10240 bfloat16 | 0 | guoyihua | 1.664 | 6.927% | -83.073 |

## 提交者的分析与经验

### 优化原理

MHCPostFwdOp 计算 `out = h_post * x_layer_out + x_res`，实际搬运和计算量都很小，属于极小访存/时延型算子。当前候选为最终生产 `mhc_post.py`（md5 `de36078d9af0b60d8b76a8ee4a7f4c47`），使用二维张量索引和单 kernel 完成逐元素混合，主要开销来自 kernel 启动和固定调度开销。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 3 个官方用例：3/3 正确，最大绝对误差均为 0；平均 **MBU 3.552%**（目标 90%，差 86.448 个百分点），MFU 0.006%。逐例：`hidden-1280` 1.78 µs / MBU 0.81%，`hidden-1920` 1.48 µs / 2.92%，`hidden-2560` 1.66 µs / 6.93%。

### 局限与回退

三个用例耗时均在 1.5～1.8 µs 量级，launch floor 主导，声明字节口径的 MBU 很低，kernel 内可优化空间有限。本次计时未锁频、宿主机独占未核实；此前误用旧版 `mhc_post.py`（md5 `b476a6af`）测得 2.719%，已替换为最终生产版并复测。

### 下一步

等待维护者按 `ascend950-profiler-locked-v1` 复测 3 例。若要进一步提升，优先评估把后处理融合进上下游算子或跨核合并启动，减少 launch 次数；单 kernel 内继续微调预计收益有限。
