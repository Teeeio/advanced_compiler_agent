# EngramGateConvFwdOp

[项目进度](../README.md) · [提交材料 84bd8186](https://github.com/Teeeio/advanced_compiler_agent/tree/84bd8186f044ac37ba7a9127378d4f7f4b0d91c6/operators/EngramGateConvFwdOp/submission) · 2026-12-31

[![EngramGateConvFwdOp · MBU 与用例覆盖](../versions/EngramGateConvFwdOp/84bd8186f044ac37ba7a9127378d4f7f4b0d91c6.svg)](../versions/EngramGateConvFwdOp/84bd8186f044ac37ba7a9127378d4f7f4b0d91c6.svg)

**自动摘录**　本轮　AscendNPU-IR 旧交付快照补测：修复 perf_opt 包导入并完成官方 4 例验证与 15 样本计时 · 瓶颈　4 例声明字节仅 0.09～3.57 MB，启动固定开销占主导，平均 MBU 6.98% 距 90% 极远…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · AscendNPU-IR

**本轮验证**　共 4 例，正确性通过 4 例。

**平均 MBU 6.977%**，距 80% 目标还差 73.023 个百分点。

已测 4 例中，0 例的 MBU 达到 80%。最低的两例依次为 `train-s32-float16`（0.589%）、`train-s128-bfloat16`（3.946%）。

**当前阻塞**　4 例声明字节仅 0.09～3.57 MB，启动固定开销占主导，平均 MBU 6.98% 距 90% 极远，MFU 不足 1%。

**下一步**　向项目方说明小形状结构上限并确认豁免/调整目标；若继续优化需换 OpenTileIR 单核降低启动开销。

**提交说明**　AscendNPU-IR 旧交付快照补测：修复 perf_opt 包导入并完成官方 4 例验证与 15 样本计时；4 例等权平均 MBU 6.98%、MFU 0.08%、平均 7.21 微秒，未达 MBU 90%。

[本路线历史最佳 6.977%](https://github.com/Teeeio/advanced_compiler_agent/commit/84bd8186f044ac37ba7a9127378d4f7f4b0d91c6)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 4/4 · MBU 6.977%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-s128-bfloat16` | H 1×128×256 bfloat16 · M=1 · Y 1×128×256 bfloat16 · alpha 1×128 float32 · conv_w 4×256 bfloat16 · d=256 · eps=1e-06 · k 1×128×256 bfloat16 · rms_w_h 256 bfloat16 · rms_w_v 256 bfloat16 · rrms_h 1×128 float32 · rrms_k 1×128 float32 · rrms_v 1×128 float32 · seq_len=128 · v 1×128×256 bfloat16 · vhat 1×128×256 bfloat16 | 0.0009766 | ascendnpuir | 5.271 | 3.946% | -76.054 |
| `train-s32-float16` | H 1×32×256 float16 · M=1 · Y 1×32×256 float16 · alpha 1×32 float32 · conv_w 4×256 float16 · d=256 · eps=1e-06 · k 1×32×256 float16 · rms_w_h 256 float16 · rms_w_v 256 float16 · rrms_h 1×32 float32 · rrms_k 1×32 float32 · rrms_v 1×32 float32 · seq_len=32 · v 1×32×256 float16 · vhat 1×32×256 float16 | 0.0001221 | ascendnpuir | 9.073 | 0.589% | -79.411 |
| `train-s64-float16` | H 2×64×512 float16 · M=2 · Y 2×64×512 float16 · alpha 2×64 float32 · conv_w 4×512 float16 · d=512 · eps=1e-06 · k 2×64×512 float16 · rms_w_h 512 float16 · rms_w_v 512 float16 · rrms_h 2×64 float32 · rrms_k 2×64 float32 · rrms_v 2×64 float32 · seq_len=64 · v 2×64×512 float16 · vhat 2×64×512 float16 | 0.0002441 | ascendnpuir | 6.066 | 6.837% | -73.163 |
| `train-s96-bfloat16` | H 3×96×768 bfloat16 · M=3 · Y 3×96×768 bfloat16 · alpha 3×96 float32 · conv_w 4×768 bfloat16 · d=768 · eps=1e-06 · k 3×96×768 bfloat16 · rms_w_h 768 bfloat16 · rms_w_v 768 bfloat16 · rrms_h 3×96 float32 · rrms_k 3×96 float32 · rrms_v 3×96 float32 · seq_len=96 · v 3×96×768 bfloat16 · vhat 3×96×768 bfloat16 | 0.0009766 | ascendnpuir | 8.411 | 16.538% | -63.462 |

## 提交者的分析与经验

### EngramGateConvFwdOp · 经验

### 优化原理

沿用旧交付优化快照（r4 final）：GateConv 前向把 RMSNorm、门控 sigmoid、vhat、因果宽度4卷积和 SiLU 残差融合进单次向量核，按行窗口批量搬运并把权重折叠到卷积。本轮修复 S1 快照缺少基线模块导出导致的导入失败，使 perf_opt 内核可直接加载。

### 实测结果

官方 4 例全部通过（Fwd 最大误差 0.00012～0.00098；Bwd 0.00047～0.00603）。15 样本、3 预热、1 GiB 刷洗开发协议：4 例等权平均 MBU 6.98%、MFU 0.08%、平均耗时 7.21 微秒（逐例见 results.jsonl）。

### 局限与回退

4 个用例数据量极小、启动开销占主导，MBU 90%/MFU 80% 的新门槛在现有用例与硬件峰值下无法达到；本轮未改内核结构，只补齐可加载性与实测证据。

### 下一步

先请项目方确认小形状结构上限豁免；若需继续，只需在 OpenTileIR 重写单核并压缩启动开销。
