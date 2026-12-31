# DeltaNetRecurrentFwdOp

[项目进度](../README.md) · [提交材料 f6132990](https://github.com/Teeeio/advanced_compiler_agent/tree/f613299097aee56d68f9b5a3f2f8a4040f5d2195/operators/DeltaNetRecurrentFwdOp/submission) · 2026-12-29

[![DeltaNetRecurrentFwdOp · MBU 与用例覆盖](../versions/DeltaNetRecurrentFwdOp/f613299097aee56d68f9b5a3f2f8a4040f5d2195.svg)](../versions/DeltaNetRecurrentFwdOp/f613299097aee56d68f9b5a3f2f8a4040f5d2195.svg)

**自动摘录**　本轮　OpenTileIR 路线重建：先加载后转 fp32 减少向量作用域，常规按列拆 64 块、B×H=32/48… · 瓶颈　小批量 5 例耗时 3.5～5.8 微秒受启动固定开销限制

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MBU 42.840%**，距 90% 目标还差 47.160 个百分点。

已测 8 例中，0 例的 MBU 达到 90%。最低的两例依次为 `serving-b1-h8-bfloat16`（9.641%）、`serving-b1-h16-bfloat16`（16.764%）。

**当前阻塞**　小批量 5 例耗时 3.5～5.8 微秒受启动固定开销限制；b8 大形状约 67%～75% MBU；与旧 AscendNPU-IR 路线 56.66% 仍有差距。

**下一步**　集中优化 b8 大形状状态矩阵搬运效率，目标把平均 MBU 提升到旧路线 56.66% 以上；改动需在 8 例全量同时核对延迟与 MBU。

**提交说明**　OpenTileIR 路线重建：先加载后转 fp32 减少向量作用域，常规按列拆 64 块、B×H=32/48 用整头内核。8 例全部验证通过（误差 0），平均 MBU 42.84%，未达 90%；32 列拆分与全部整头均未全面采用。

[本路线历史最佳 42.840%](https://github.com/Teeeio/advanced_compiler_agent/commit/f613299097aee56d68f9b5a3f2f8a4040f5d2195)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 8/8 · MBU 42.840%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `serving-b1-h16-bfloat16` | beta 1×16 bfloat16 · k 1×16×128 bfloat16 · new_state 1×16×128×128 bfloat16 · o 1×16×128 bfloat16 · q 1×16×128 bfloat16 · state 1×16×128×128 bfloat16 · v 1×16×128 bfloat16 | 0 | opentile | 3.971 | 16.764% | -73.236 |
| `serving-b1-h32-bfloat16` | beta 1×32 bfloat16 · k 1×32×128 bfloat16 · new_state 1×32×128×128 bfloat16 · o 1×32×128 bfloat16 · q 1×32×128 bfloat16 · state 1×32×128×128 bfloat16 · v 1×32×128 bfloat16 | 0 | opentile | 4.968 | 26.794% | -63.206 |
| `serving-b1-h48-bfloat16` | beta 1×48 bfloat16 · k 1×48×128 bfloat16 · new_state 1×48×128×128 bfloat16 · o 1×48×128 bfloat16 · q 1×48×128 bfloat16 · state 1×48×128×128 bfloat16 · v 1×48×128 bfloat16 | 0 | opentile | 5.437 | 36.729% | -53.271 |
| `serving-b1-h64-bfloat16` | beta 1×64 bfloat16 · k 1×64×128 bfloat16 · new_state 1×64×128×128 bfloat16 · o 1×64×128 bfloat16 · q 1×64×128 bfloat16 · state 1×64×128×128 bfloat16 · v 1×64×128 bfloat16 | 0 | opentile | 6.911 | 38.526% | -51.474 |
| `serving-b1-h8-bfloat16` | beta 1×8 bfloat16 · k 1×8×128 bfloat16 · new_state 1×8×128×128 bfloat16 · o 1×8×128 bfloat16 · q 1×8×128 bfloat16 · state 1×8×128×128 bfloat16 · v 1×8×128 bfloat16 | 0 | opentile | 3.452 | 9.641% | -80.359 |
| `serving-b8-h32-bfloat16` | beta 8×32 bfloat16 · k 8×32×128 bfloat16 · new_state 8×32×128×128 bfloat16 · o 8×32×128 bfloat16 · q 8×32×128 bfloat16 · state 8×32×128×128 bfloat16 · v 8×32×128 bfloat16 | 0 | opentile | 16.120 | 66.068% | -23.932 |
| `serving-b8-h48-bfloat16` | beta 8×48 bfloat16 · k 8×48×128 bfloat16 · new_state 8×48×128×128 bfloat16 · o 8×48×128 bfloat16 · q 8×48×128 bfloat16 · state 8×48×128×128 bfloat16 · v 8×48×128 bfloat16 | 0 | opentile | 22.081 | 72.347% | -17.653 |
| `serving-b8-h64-bfloat16` | beta 8×64 bfloat16 · k 8×64×128 bfloat16 · new_state 8×64×128×128 bfloat16 · o 8×64×128 bfloat16 · q 8×64×128 bfloat16 · state 8×64×128×128 bfloat16 · v 8×64×128 bfloat16 | 0 | opentile | 28.081 | 75.850% | -14.150 |

## 提交者的分析与经验

### DeltaNetRecurrentFwdOp · OpenTileIR 经验

### 优化原理

单个 token 的递推需要读取整个 `[Dk,Dv]` 状态矩阵、做两次状态收缩并更新状态。OpenTileIR 内核先发所有全局加载再统一转 fp32，减少向量作用域和同步次数；常规按输出列拆成 64 列块增加程序数，对 `B×H=32/48` 的网格以及不能整除 64 的情况改用整头内核减少重复加载。

### 实测结果

官方 Verify 8/8 通过（最大绝对误差 0）。快速 3 样本开发协议 8 例等权平均 MBU 42.84%，平均耗时 11.4 微秒；`serving-b8-h32-bfloat16` 约 15.9 微秒、`serving-b8-h64-bfloat16` 约 28.4 微秒，`serving-b8-h48-bfloat16` 约 21.6 微秒（MBU 约 67%/74%/75%），`serving-b1-h8-bfloat16` 约 3.5 微秒。旧路线记录 56.66% MBU。

### 局限与回退

小批量 5 例只有 3.5～5.8 微秒，主要受启动固定开销限制；32 列拆分虽然并行更多，但由于重复加载 q/k 与更差的搬运粒度反而变慢（`serving-b8-h64` 约 51.6 微秒对 28.4 微秒），已回退；整头模式只在 `B×H=32/48` 有收益。平均 MBU 与旧 AscendNPU-IR 的 56.66% 仍有差距。

### 下一步

集中优化 b8 大形状的状态矩阵搬运效率（当前约 75% MBU，离带宽上限仍有空间）并检查能否用更少向量操作完成两次状态收缩；小批量保持现状，改动需在 8 例全量上同时验证延迟与 MBU。
