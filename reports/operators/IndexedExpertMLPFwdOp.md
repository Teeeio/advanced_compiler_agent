# IndexedExpertMLPFwdOp

[项目进度](../README.md) · [提交材料 72772432](https://github.com/Teeeio/advanced_compiler_agent/tree/72772432c178f04dc5f103f9093658b41cf9dc26/operators/IndexedExpertMLPFwdOp/submission) · 2026-12-29

[![IndexedExpertMLPFwdOp · MBU 与用例覆盖](../versions/IndexedExpertMLPFwdOp/72772432c178f04dc5f103f9093658b41cf9dc26.svg)](../versions/IndexedExpertMLPFwdOp/72772432c178f04dc5f103f9093658b41cf9dc26.svg)

**自动摘录**　本轮　复测原迁移候选，8/8 例全部正确，平均 MBU 94.8200% · 下一步　在锁频、独占条件下复测八例，核对 Qwen3 t32 两种精度的波动、活跃专家数和路由统计路径

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 wangsicheng · AscendNPU-IR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MBU 94.820%**，相对 90% 目标的余量为 4.820 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 8 例中，8 例的 MBU 达到 90%。最低的两例依次为 `qwen3-235b-t32-float16`（91.067%）、`qwen3-235b-t32-bfloat16`（91.069%）。

**下一步**　在锁频、独占条件下复测八例，核对 Qwen3 t32 两种精度的波动、活跃专家数和路由统计路径。

**提交说明**　复测原迁移候选，8/8 例全部正确，平均 MBU 94.8200%。单 token 直连和多 token 分组均已核对。950PR 开发实测，未锁频。

[本路线历史最佳 94.820%](https://github.com/Teeeio/advanced_compiler_agent/commit/72772432c178f04dc5f103f9093658b41cf9dc26)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 6/6 · MBU 96.071%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-t1-bfloat16` | hidden_states 1×7168 bfloat16 · output 1×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 1×8 int32 · topk_weights 1×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0001221 | ['AscendIndexedExpertGateUpKernel', 'gate_up_forward/direct', 'AscendIndexedExpertDownKernel', 'down_forward/direct', 'AscendIndexedWeightedReduceKernel', 'wr_forward'] | 448.935 | 98.103% | +8.103 |
| `ds-v3-t1-float16` | hidden_states 1×7168 float16 · output 1×7168 float16 · routed_scaling_factor=1.0 · topk_ids 1×8 int32 · topk_weights 1×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | 7.629e-06 | ['AscendIndexedExpertGateUpKernel', 'gate_up_forward/direct', 'AscendIndexedExpertDownKernel', 'down_forward/direct', 'AscendIndexedWeightedReduceKernel', 'wr_forward'] | 449.347 | 98.013% | +8.013 |
| `ds-v3-t32-bfloat16` | hidden_states 32×7168 bfloat16 · output 32×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0001221 | ['AscendIndexedRouteStatsKernel', 'route_stats_forward', 'AscendIndexedExpertGateUpKernel', 'gate_up_forward/grouped', 'AscendIndexedExpertDownKernel', 'down_forward/grouped', 'AscendIndexedWeightedReduceKernel', 'wr_forward'] | 9232.546 | 94.812% | +4.812 |
| `ds-v3-t32-float16` | hidden_states 32×7168 float16 · output 32×7168 float16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | 3.052e-05 | ['AscendIndexedRouteStatsKernel', 'route_stats_forward', 'AscendIndexedExpertGateUpKernel', 'gate_up_forward/grouped', 'AscendIndexedExpertDownKernel', 'down_forward/grouped', 'AscendIndexedWeightedReduceKernel', 'wr_forward'] | 9239.151 | 94.744% | +4.744 |
| `ds-v3-t64-bfloat16` | hidden_states 64×7168 bfloat16 · output 64×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 64×8 int32 · topk_weights 64×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0001221 | ['AscendIndexedRouteStatsKernel', 'route_stats_forward', 'AscendIndexedExpertGateUpKernel', 'gate_up_forward/grouped', 'AscendIndexedExpertDownKernel', 'down_forward/grouped', 'AscendIndexedWeightedReduceKernel', 'wr_forward'] | 12699.104 | 95.378% | +5.378 |
| `ds-v3-t64-float16` | hidden_states 64×7168 float16 · output 64×7168 float16 · routed_scaling_factor=1.0 · topk_ids 64×8 int32 · topk_weights 64×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | 1.526e-05 | ['AscendIndexedRouteStatsKernel', 'route_stats_forward', 'AscendIndexedExpertGateUpKernel', 'gate_up_forward/grouped', 'AscendIndexedExpertDownKernel', 'down_forward/grouped', 'AscendIndexedWeightedReduceKernel', 'wr_forward'] | 12699.947 | 95.372% | +5.372 |

### Qwen3-235B · 性能已测 2/2 · MBU 91.068%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t32-bfloat16` | hidden_states 32×4096 bfloat16 · output 32×4096 bfloat16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | 6.104e-05 | ['AscendIndexedRouteStatsKernel', 'route_stats_forward', 'AscendIndexedExpertGateUpKernel', 'gate_up_forward/grouped', 'AscendIndexedExpertDownKernel', 'down_forward/grouped', 'AscendIndexedWeightedReduceKernel', 'wr_forward'] | 2953.716 | 91.069% | +1.069 |
| `qwen3-235b-t32-float16` | hidden_states 32×4096 float16 · output 32×4096 float16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | 7.629e-06 | ['AscendIndexedRouteStatsKernel', 'route_stats_forward', 'AscendIndexedExpertGateUpKernel', 'gate_up_forward/grouped', 'AscendIndexedExpertDownKernel', 'down_forward/grouped', 'AscendIndexedWeightedReduceKernel', 'wr_forward'] | 2953.777 | 91.067% | +1.067 |

## 提交者的分析与经验

### IndexedExpertMLPFwdOp · 950PR 开发复测

### 优化原理

单 token 直连，省去路由统计，按列窗口拆分专家矩阵乘。多 token 先统计路由，再按专家分组复用权重。两条路径都执行门控、下投影和加权归约。按最后一次预热的调用记录核对实际分支，活跃专家数取自本次输入。

### 实测结果

复测原迁移候选，8/8 例全部正确，平均 MBU 94.8200%。单 token 直连和多 token 分组均已核对。950PR 开发实测，未锁频。 2026-12-28 沿用 S1 源码，先校验全部用例，再以相同种子逐例校验并计时。已从归档复核 120 个 FFTS 窗口。表中正确性按已检查的输出数统计。

| 官方用例 | 路径与实际激活数 | 正确性 | 设备均时 μs | MBU |
|---|---|---:|---:|---:|
| `ds-v3-t1-float16` | direct，8 个活跃专家 | 1/1 | 449.3467 | 98.0134% |
| `ds-v3-t1-bfloat16` | direct，8 个活跃专家 | 1/1 | 448.9349 | 98.1033% |
| `ds-v3-t32-float16` | grouped，159 个活跃专家 | 1/1 | 9239.1513 | 94.7442% |
| `ds-v3-t32-bfloat16` | grouped，159 个活跃专家 | 1/1 | 9232.5464 | 94.8120% |
| `ds-v3-t64-float16` | grouped，220 个活跃专家 | 1/1 | 12699.9468 | 95.3721% |
| `ds-v3-t64-bfloat16` | grouped，220 个活跃专家 | 1/1 | 12699.1036 | 95.3784% |
| `qwen3-235b-t32-float16` | grouped，114 个活跃专家 | 1/1 | 2953.7773 | 91.0673% |
| `qwen3-235b-t32-bfloat16` | grouped，114 个活跃专家 | 1/1 | 2953.7163 | 91.0692% |

<details>
<summary>原迁移时的历史记录 · 不计入本轮</summary>

S1 补交时未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/IndexedExpertMLPFwdOp/perf/perf_records.jsonl)，旧版 8 条记录的 MBU 均值为 94.4167%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `ds-v3-t1-bfloat16` | 462.4170 | 95.2430 | 同名，非同条件对照 |
| `ds-v3-t1-float16` | 462.0000 | 95.3290 | 同名，非同条件对照 |
| `ds-v3-t32-bfloat16` | 9671.0000 | 90.5135 | 同名，非同条件对照 |
| `ds-v3-t32-float16` | 9370.7000 | 93.4142 | 同名，非同条件对照 |
| `ds-v3-t64-bfloat16` | 12905.4830 | 93.8531 | 同名，非同条件对照 |
| `ds-v3-t64-float16` | 12541.5330 | 96.5767 | 同名，非同条件对照 |
| `qwen3-235b-t32-bfloat16` | 2864.6000 | 93.9023 | 同名，非同条件对照 |
| `qwen3-235b-t32-float16` | 2787.4500 | 96.5013 | 同名，非同条件对照 |

</details>

### 局限与回退

八例均超过 90%。两例 Qwen3 235B 的均时约 2.954 ms，最低为 `qwen3-235b-t32-float16` 的 91.0673%。新输入的路由分布变化会影响权重复用。旧记录指向含 `torch.bmm` 的适配层，无法确认当时实际运行的内核，跨批分数差不能作为本次提速证据。

未确认宿主机独占。本次没有更换候选，未做同条件优化前后对照，成绩仅供开发审核。正式验收待复验。

### 下一步

在锁频、独占条件下复测八例，核对 Qwen3 t32 两种精度的波动、活跃专家数和路由统计路径。
