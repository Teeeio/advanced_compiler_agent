# SSDRecurrentFwdOp

[项目进度](../README.md) · [提交材料 c9d900a0](https://github.com/Teeeio/advanced_compiler_agent/tree/c9d900a0cb8d3336d3d3125e2984663c2caec843/operators/SSDRecurrentFwdOp/submission) · 2026-12-29

[![SSDRecurrentFwdOp · MBU 与用例覆盖](../versions/SSDRecurrentFwdOp/c9d900a0cb8d3336d3d3125e2984663c2caec843.svg)](../versions/SSDRecurrentFwdOp/c9d900a0cb8d3336d3d3125e2984663c2caec843.svg)

**自动摘录**　本轮　复测原迁移候选，4/4 例的输出和更新后状态均正确 · 下一步　在锁频、独占条件下重测四例，核对每轮状态重置、两例 1p3b 的波动及 2p7b 的声明流量

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 wangsicheng · AscendNPU-IR

**本轮验证**　共 4 例，正确性通过 4 例。

**平均 MBU 90.321%**，相对 90% 目标的余量为 0.321 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 4 例中，2 例的 MBU 达到 90%。最低的两例依次为 `mamba2-1p3b-bfloat16`（78.442%）、`mamba2-1p3b-float16`（78.446%）。

**下一步**　在锁频、独占条件下重测四例，核对每轮状态重置、两例 1p3b 的波动及 2p7b 的声明流量。

**提交说明**　复测原迁移候选，4/4 例的输出和更新后状态均正确。平均 MBU 90.3208%，高于目标 0.3208 个百分点。950PR 开发实测，未锁频。

[本路线历史最佳 90.321%](https://github.com/Teeeio/advanced_compiler_agent/commit/c9d900a0cb8d3336d3d3125e2984663c2caec843)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 4/4 · MBU 90.321%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-bfloat16` | A 64×64×128 float32 · B_in 1×1×128 bfloat16 · C_in 1×1×128 bfloat16 · dt 1×64×64 float32 · state 1×64×64×128 float32 · x 1×64×64 bfloat16 · y_out 1×64×64 float32 | 1.49e-07 | ['AscendSSDRecurrentKernel'] | 5.046 | 78.442% | -11.558 |
| `mamba2-1p3b-float16` | A 64×64×128 float32 · B_in 1×1×128 float16 · C_in 1×1×128 float16 · dt 1×64×64 float32 · state 1×64×64×128 float32 · x 1×64×64 float16 · y_out 1×64×64 float32 | 1.788e-07 | ['AscendSSDRecurrentKernel'] | 5.046 | 78.446% | -11.554 |
| `mamba2-2p7b-float16` | A 80×64×128 float32 · B_in 8×1×128 float16 · C_in 8×1×128 float16 · dt 8×80×64 float32 · state 8×80×64×128 float32 · x 8×80×64 float16 · y_out 8×80×64 float32 | 2.086e-07 | ['AscendSSDRecurrentKernel'] | 25.066 | 112.147% | +22.147 |
| `mamba2-780m-float16` | A 48×64×128 float32 · B_in 32×1×128 float16 · C_in 32×1×128 float16 · dt 32×48×64 float32 · state 32×48×64×128 float32 · x 32×48×64 float16 · y_out 32×48×64 float32 | 2.384e-07 | ['AscendSSDRecurrentKernel'] | 69.945 | 92.248% | +2.248 |

## 提交者的分析与经验

### SSDRecurrentFwdOp · 950PR 开发复测

### 优化原理

`scans.py` 注册 `AscendSSDRecurrentKernel`，调用配套快照，将递推更新和输出投影融合。四例的头维度均为 64，按 64 行分块。按源码的自动策略，FP32 状态不超过 32 MiB 时写回采用 `WBH_FV`，更大的状态采用默认策略。表中策略按输入尺寸和源码推导，未单独测量缓存命中率。

### 实测结果

复测原迁移候选，4/4 例的输出和更新后状态均正确。平均 MBU 90.3208%，高于目标 0.3208 个百分点。950PR 开发实测，未锁频。 2026-12-28 沿用 S1 源码，先校验全部用例，再以相同种子逐例校验并计时。已从归档复核 60 个 FFTS 窗口。表中正确性按已检查的输出数统计。

| 官方用例 | 状态大小与写回策略 | 正确性 | 设备均时 μs | MBU |
|---|---|---:|---:|---:|
| `mamba2-1p3b-float16` | 2 MiB，WBH_FV | 2/2 | 5.0456 | 78.4462% |
| `mamba2-1p3b-bfloat16` | 2 MiB，WBH_FV | 2/2 | 5.0459 | 78.4420% |
| `mamba2-2p7b-float16` | 20 MiB，WBH_FV | 2/2 | 25.0665 | 112.1473% |
| `mamba2-780m-float16` | 48 MiB，默认写回 | 2/2 | 69.9445 | 92.2477% |

<details>
<summary>原迁移时的历史记录 · 不计入本轮</summary>

S1 补交时未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/SSDRecurrentFwdOp/perf/perf_records.jsonl)，旧版 4 条记录的 MBU 均值为 91.3726%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `mamba2-1p3b-bfloat16` | 4.9230 | 80.3998 | 同名，非同条件对照 |
| `mamba2-1p3b-float16` | 4.9580 | 79.8322 | 同名，非同条件对照 |
| `mamba2-2p7b-float16` | 25.0990 | 112.0019 | 同名，非同条件对照 |
| `mamba2-780m-float16` | 69.1880 | 93.2564 | 同名，非同条件对照 |

</details>

### 局限与回退

两例 1p3b 的设备均时都约 5.05 μs，MBU 约 78.44%。2p7b 的 112.1473% 为声明流量与计时之比，保留原值，不能解释为实测物理带宽超过峰值。本批只有 2/4 例单独达到 90%，算子均值余量小。

未确认宿主机独占。本次没有更换候选，未做同条件优化前后对照，成绩仅供开发审核。正式验收待复验。

### 下一步

在锁频、独占条件下重测四例，核对每轮状态重置、两例 1p3b 的波动及 2p7b 的声明流量。
