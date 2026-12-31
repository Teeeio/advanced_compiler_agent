# EngramGateConvBwdOp

[项目进度](../README.md) · [提交材料 e13f81c6](https://github.com/Teeeio/advanced_compiler_agent/tree/e13f81c6659ce05a994e7df18ed82e8c2c438170/operators/EngramGateConvBwdOp/submission) · 2026-12-31

[![EngramGateConvBwdOp · MBU 与用例覆盖](../versions/EngramGateConvBwdOp/e13f81c6659ce05a994e7df18ed82e8c2c438170.svg)](../versions/EngramGateConvBwdOp/e13f81c6659ce05a994e7df18ed82e8c2c438170.svg)

**自动摘录**　本轮　AscendNPU-IR 旧交付快照补测：修复 perf_opt 包导入并完成官方 4 例验证与 15 样本计时 · 瓶颈　4 例声明字节仅 0.09～3.57 MB，启动固定开销占主导，平均 MBU 8.47% 距 90% 极远…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · AscendNPU-IR

**本轮验证**　共 4 例，正确性通过 4 例。

**平均 MBU 8.471%**，距 80% 目标还差 71.529 个百分点。

已测 4 例中，0 例的 MBU 达到 80%。最低的两例依次为 `train-s32-float16`（1.793%）、`train-s128-bfloat16`（5.190%）。

**当前阻塞**　4 例声明字节仅 0.09～3.57 MB，启动固定开销占主导，平均 MBU 8.47% 距 90% 极远，MFU 不足 1%。

**下一步**　向项目方说明小形状结构上限并确认豁免/调整目标；若继续优化需换 OpenTileIR 单核降低启动开销。

**提交说明**　AscendNPU-IR 旧交付快照补测：修复 perf_opt 包导入并完成官方 4 例验证与 15 样本计时；4 例等权平均 MBU 8.47%、MFU 0.15%、平均 7.84 微秒，未达 MBU 90%。

[本路线历史最佳 8.471%](https://github.com/Teeeio/advanced_compiler_agent/commit/e13f81c6659ce05a994e7df18ed82e8c2c438170)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 4/4 · MBU 8.471%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-s128-bfloat16` | H 1×128×256 bfloat16 · M=1 · alpha 1×128 float32 · conv_w 4×256 bfloat16 · d=256 · dH 1×128×256 bfloat16 · dY 1×128×256 bfloat16 · dconv_w 4×256 float32 · dk 1×128×256 bfloat16 · drms_w_h 256 float32 · drms_w_v 256 float32 · dv 1×128×256 bfloat16 · eps=1e-06 · k 1×128×256 bfloat16 · rms_w_h 256 bfloat16 · rms_w_v 256 bfloat16 · rrms_h 1×128 float32 · rrms_k 1×128 float32 · rrms_v 1×128 float32 · seq_len=128 · v 1×128×256 bfloat16 · vhat 1×128×256 bfloat16 | 0.003595 | ascendnpuir | 6.449 | 5.190% | -74.810 |
| `train-s32-float16` | H 1×32×256 float16 · M=1 · alpha 1×32 float32 · conv_w 4×256 float16 · d=256 · dH 1×32×256 float16 · dY 1×32×256 float16 · dconv_w 4×256 float32 · dk 1×32×256 float16 · drms_w_h 256 float32 · drms_w_v 256 float32 · dv 1×32×256 float16 · eps=1e-06 · k 1×32×256 float16 · rms_w_h 256 float16 · rms_w_v 256 float16 · rrms_h 1×32 float32 · rrms_k 1×32 float32 · rrms_v 1×32 float32 · seq_len=32 · v 1×32×256 float16 · vhat 1×32×256 float16 | 0.0004699 | ascendnpuir | 4.908 | 1.793% | -78.207 |
| `train-s64-float16` | H 2×64×512 float16 · M=2 · alpha 2×64 float32 · conv_w 4×512 float16 · d=512 · dH 2×64×512 float16 · dY 2×64×512 float16 · dconv_w 4×512 float32 · dk 2×64×512 float16 · drms_w_h 512 float32 · drms_w_v 512 float32 · dv 2×64×512 float16 · eps=1e-06 · k 2×64×512 float16 · rms_w_h 512 float16 · rms_w_v 512 float16 · rrms_h 2×64 float32 · rrms_k 2×64 float32 · rrms_v 2×64 float32 · seq_len=64 · v 2×64×512 float16 · vhat 2×64×512 float16 | 0.0008193 | ascendnpuir | 7.952 | 8.402% | -71.598 |
| `train-s96-bfloat16` | H 3×96×768 bfloat16 · M=3 · alpha 3×96 float32 · conv_w 4×768 bfloat16 · d=768 · dH 3×96×768 bfloat16 · dY 3×96×768 bfloat16 · dconv_w 4×768 float32 · dk 3×96×768 bfloat16 · drms_w_h 768 float32 · drms_w_v 768 float32 · dv 3×96×768 bfloat16 · eps=1e-06 · k 3×96×768 bfloat16 · rms_w_h 768 bfloat16 · rms_w_v 768 bfloat16 · rrms_h 3×96 float32 · rrms_k 3×96 float32 · rrms_v 3×96 float32 · seq_len=96 · v 3×96×768 bfloat16 · vhat 3×96×768 bfloat16 | 0.006027 | ascendnpuir | 12.065 | 18.499% | -61.501 |

## 提交者的分析与经验

### EngramGateConvBwdOp · 经验

### 优化原理

沿用旧交付优化快照（r6 final）：GateConv 反向把 SiLU 残差反传、卷积反传、RMSNorm 反传和门控反传按阶段融合，权重梯度在 fp32 累加。本轮修复 S1 快照缺少基线模块导出导致的导入失败，使 perf_opt 内核可直接加载。

### 实测结果

官方 4 例全部通过（Fwd 最大误差 0.00012～0.00098；Bwd 0.00047～0.00603）。15 样本、3 预热、1 GiB 刷洗开发协议：4 例等权平均 MBU 8.47%、MFU 0.15%、平均耗时 7.84 微秒（逐例见 results.jsonl）。

### 局限与回退

4 个用例数据量极小、启动开销占主导，MBU 90%/MFU 80% 的新门槛在现有用例与硬件峰值下无法达到；本轮未改内核结构，只补齐可加载性与实测证据。

### 下一步

先请项目方确认小形状结构上限豁免；若需继续，只需在 OpenTileIR 重写单核并压缩启动开销。
