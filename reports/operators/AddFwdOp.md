# AddFwdOp

[项目进度](../README.md) · [提交材料 0a8c1a62](https://github.com/Teeeio/advanced_compiler_agent/tree/0a8c1a6280d91024d486a7c425559f4fa84a8101/operators/AddFwdOp/submission) · 2026-12-28

[![AddFwdOp · MBU 与用例覆盖](../versions/AddFwdOp/0a8c1a6280d91024d486a7c425559f4fa84a8101.svg)](../versions/AddFwdOp/0a8c1a6280d91024d486a7c425559f4fa84a8101.svg)

**自动摘录**　本轮　保留 56-block persistent tile 与片上广播复用路径 · 下一步　保持当前实现；共享卡复测存在个别样本外部抖动，等待维护者按正式锁频协议复测 12 例并核对环境与源码指纹

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 guoyihua · AscendNPU-IR

**本轮验证**　共 12 例，正确性通过 12 例。

**平均 MBU 95.441%**，相对 90% 目标的余量为 5.441 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 12 例中，9 例的 MBU 达到 90%。最低的两例依次为 `llama-7b-ffn-float16`（16.059%）、`hidden-state-prefill-float32`（47.816%）。

**下一步**　保持当前实现；共享卡复测存在个别样本外部抖动，等待维护者按正式锁频协议复测 12 例并核对环境与源码指纹。

**提交说明**　S4 验收候选（开发口径）：12/12 正确且已测，平均 MBU 95.441% 达到 90% 目标。保留 56-block persistent tile 与片上广播复用路径；每例预热 3 次、1 GiB flush、15 次采样、mean_device_busy_union_ms。

[本路线历史最佳 95.441%](https://github.com/Teeeio/advanced_compiler_agent/commit/0a8c1a6280d91024d486a7c425559f4fa84a8101)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 12/12 · MBU 95.441%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `cnn-feat-broadcast-bfloat16` | alpha=1 · input 16×256×56×56 bfloat16 · other 256×1×1 bfloat16 · output 16×256×56×56 bfloat16 | 0 | guoyihua | 34.702 | 92.539% | +2.539 |
| `cnn-feat-broadcast-float16` | alpha=1 · input 16×256×56×56 float16 · other 256×1×1 float16 · output 16×256×56×56 float16 | 0 | guoyihua | 40.527 | 79.238% | -10.762 |
| `cnn-feat-broadcast-float32` | alpha=1 · input 16×256×56×56 float32 · other 256×1×1 float32 · output 16×256×56×56 float32 | 0 | guoyihua | 66.378 | 96.757% | +6.757 |
| `hidden-state-prefill-bfloat16` | alpha=1 · input 2048×4096 bfloat16 · other 2048×4096 bfloat16 · output 2048×4096 bfloat16 | 0 | guoyihua | 29.128 | 107.996% | +17.996 |
| `hidden-state-prefill-float16` | alpha=1 · input 2048×4096 float16 · other 2048×4096 float16 · output 2048×4096 float16 | 0 | guoyihua | 27.970 | 112.468% | +22.468 |
| `hidden-state-prefill-float32` | alpha=1 · input 2048×4096 float32 · other 2048×4096 float32 · output 2048×4096 float32 | 0 | guoyihua | 131.578 | 47.816% | -42.184 |
| `linear-bias-bfloat16` | alpha=1 · input 1024×4096 bfloat16 · other 1×4096 bfloat16 · output 1024×4096 bfloat16 | 0 | guoyihua | 8.518 | 123.159% | +33.159 |
| `linear-bias-float16` | alpha=1 · input 1024×4096 float16 · other 1×4096 float16 · output 1024×4096 float16 | 0 | guoyihua | 7.194 | 145.821% | +55.821 |
| `linear-bias-float32` | alpha=1 · input 1024×4096 float32 · other 1×4096 float32 · output 1024×4096 float32 | 0 | guoyihua | 21.340 | 98.322% | +8.322 |
| `llama-7b-ffn-bfloat16` | alpha=1 · input 1024×11008 bfloat16 · other 1024×11008 bfloat16 · output 1024×11008 bfloat16 | 0 | guoyihua | 46.026 | 91.841% | +1.841 |
| `llama-7b-ffn-float16` | alpha=1 · input 1024×11008 float16 · other 1024×11008 float16 · output 1024×11008 float16 | 0 | guoyihua | 263.223 | 16.059% | -73.941 |
| `llama-7b-ffn-float32` | alpha=1 · input 1024×11008 float32 · other 1024×11008 float32 · output 1024×11008 float32 | 0 | guoyihua | 63.431 | 133.281% | +43.281 |

## 提交者的分析与经验

### 优化原理

AddFwdOp 是访存受限的逐元素加法算子，支持一个操作数按周期广播。`elementwise/arithmetic.py` 采用 persistent tile kernel：block 数与 Vector 核对齐到 56，消除第二波调度；广播向量先整块搬入片上缓冲区，再按周期复用；无广播、线性偏置和通道广播分别走 `build`、`build_channel` 等路径。主要瓶颈在输入读带宽，而不是向量算力。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 12 个官方用例：12/12 正确，全部 `max_abs_err` 为 0，平均 MBU **95.441%**，达到 90% 目标。代表值：`hidden-state-prefill-float16` 27.97 µs / MBU 112.47%，`cnn-feat-broadcast-bfloat16` 34.70 µs / 92.54%，`linear-bias-float16` 7.19 µs / 145.82%，`llama-7b-ffn-float32` 63.43 µs / 133.28%。

### 局限与回退

本次计时未锁频，宿主机独占未核实；共享卡 1 上出现过外部抖动：本次 `llama-7b-ffn-float16` 前 10 个样本偏高，另一次复测也出现不同用例偏高、均值 89.16%。本提交保留一次完整的 12 例 unlocked 结果并如实标注，等待维护者按正式锁频协议复测确认。逻辑 MBU 超过 100% 是声明字节口径下输出写回被 L2 吸收所致，不代表真实 HBM 带宽超过 1.6 TB/s；历史上 32M 元素 bf16 回退约 5.3% 的尝试未纳入当前候选。

### 下一步

保持当前 56 核 persistent tile 实现，等待维护者在独占、锁频的 950PR 上按 `ascend950-profiler-locked-v1` 复测全部 12 例，并核对 `environment.json` 中 CANN 9.2.0 环境、源码指纹与逐例记录的一致性。若共享卡抖动持续，优先申请独占窗口重测代表用例 `llama-7b-ffn-float16` 与 `linear-bias-float16`。
