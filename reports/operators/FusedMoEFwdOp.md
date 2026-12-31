# FusedMoEFwdOp

[项目进度](../README.md) · [提交材料 ded0fb14](https://github.com/Teeeio/advanced_compiler_agent/tree/ded0fb14e8f645bb58d7c6d011599746447d7eb2/operators/FusedMoEFwdOp/submission) · 2026-12-25

[![FusedMoEFwdOp · MBU 与用例覆盖](../versions/FusedMoEFwdOp/ded0fb14e8f645bb58d7c6d011599746447d7eb2.svg)](../versions/FusedMoEFwdOp/ded0fb14e8f645bb58d7c6d011599746447d7eb2.svg)

**自动摘录**　本轮　按路由规模选择解码实现，调整专家遍历顺序 · 下一步　优先在满足验收条件的环境复核临界成绩

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 wuzhipeng · AscendNPU-IR

**本轮验证**　共 12 例，正确性通过 12 例。

**平均 MBU 90.103%**，相对 90% 目标的余量为 0.103 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 12 例中，6 例的 MBU 达到 90%。最低的两例依次为 `qwen3-235b-prefill-bfloat16`（73.841%）、`kimi-k2-prefill-bfloat16`（78.956%）。

**下一步**　优先在满足验收条件的环境复核临界成绩。

**提交说明**　按路由规模选择解码实现，调整专家遍历顺序。R35 开发复测仅高于目标约 0.10 个百分点。

[本路线历史最佳 90.103%](https://github.com/Teeeio/advanced_compiler_agent/commit/ded0fb14e8f645bb58d7c6d011599746447d7eb2)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 2/2 · MBU 89.331%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-grouped-decode-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 512×256 float32 · hidden_states 512×7168 bfloat16 · num_expert_group=8 · output 512×7168 bfloat16 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0002441 | down_mega | 9658.761 | 98.700% | +8.700 |
| `ds-v3-grouped-prefill-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 4096×256 float32 · hidden_states 4096×7168 bfloat16 · num_expert_group=8 · output 4096×7168 bfloat16 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0002441 | staged | 14828.004 | 79.962% | -10.038 |

### GPT-OSS-120B · 性能已测 2/2 · MBU 90.847%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-decode-bfloat16` | activation=swigluoai · b_down 128×2880 bfloat16 · b_gate_up 128×5760 bfloat16 · gating_output 64×128 float32 · hidden_states 64×2880 bfloat16 · num_expert_group=1 · output 64×2880 bfloat16 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=4 · topk_group=1 · w_down 128×2880×2880 bfloat16 · w_gate_up 128×5760×2880 bfloat16 | 0.001953 | staged | 3418.674 | 97.399% | +7.399 |
| `gpt-oss-120b-prefill-bfloat16` | activation=swigluoai · b_down 128×2880 bfloat16 · b_gate_up 128×5760 bfloat16 · gating_output 4096×128 float32 · hidden_states 4096×2880 bfloat16 · num_expert_group=1 · output 4096×2880 bfloat16 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=4 · topk_group=1 · w_down 128×2880×2880 bfloat16 · w_gate_up 128×5760×2880 bfloat16 | 0.00293 | down_mega | 4761.287 | 84.294% | -5.706 |

### GPT-OSS-20B · 性能已测 1/1 · MBU 88.326%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-20b-prefill-bfloat16` | activation=swigluoai · b_down 32×2880 bfloat16 · b_gate_up 32×5760 bfloat16 · gating_output 1024×32 float32 · hidden_states 1024×2880 bfloat16 · num_expert_group=1 · output 1024×2880 bfloat16 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=4 · topk_group=1 · w_down 32×2880×2880 bfloat16 · w_gate_up 32×5760×2880 bfloat16 | 0.001953 | down_mega | 1135.710 | 88.326% | -1.674 |

### Kimi K2 · 性能已测 2/2 · MBU 88.499%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-decode-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 512×256 float32 · hidden_states 512×7168 bfloat16 · num_expert_group=1 · output 512×7168 bfloat16 · renormalize=True · routed_scaling_factor=2.827 · scoring_func=sigmoid · top_k=8 · topk_group=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0002441 | down_mega | 9442.821 | 98.042% | +8.042 |
| `kimi-k2-prefill-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 4096×256 float32 · hidden_states 4096×7168 bfloat16 · num_expert_group=1 · output 4096×7168 bfloat16 · renormalize=True · routed_scaling_factor=2.827 · scoring_func=sigmoid · top_k=8 · topk_group=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0002441 | staged | 14319.768 | 78.956% | -11.044 |

### Qwen3-235B · 性能已测 3/3 · MBU 90.117%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-decode-bfloat16` | activation=silu_and_mul · gating_output 512×128 float32 · hidden_states 512×4096 bfloat16 · num_expert_group=1 · output 512×4096 bfloat16 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | 6.104e-05 | down_mega | 3079.458 | 98.241% | +8.241 |
| `qwen3-235b-decode-float16` | activation=silu_and_mul · gating_output 512×128 float32 · hidden_states 512×4096 float16 · num_expert_group=1 · output 512×4096 float16 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | 7.629e-06 | down_mega | 3078.599 | 98.269% | +8.269 |
| `qwen3-235b-prefill-bfloat16` | activation=silu_and_mul · gating_output 4096×128 float32 · hidden_states 4096×4096 bfloat16 · num_expert_group=1 · output 4096×4096 bfloat16 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | 0.0001221 | qwen3_order | 4148.316 | 73.841% | -16.159 |

### Qwen3-30B · 性能已测 2/2 · MBU 92.602%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-30b-decode-b1-bfloat16` | activation=silu_and_mul · gating_output 1×128 float32 · hidden_states 1×2048 bfloat16 · num_expert_group=1 · output 1×2048 bfloat16 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · w_down 128×2048×768 bfloat16 · w_gate_up 128×1536×2048 bfloat16 | 1.526e-05 | unknown | 53.768 | 87.768% | -2.232 |
| `qwen3-30b-decode-b32-bfloat16` | activation=silu_and_mul · gating_output 32×128 float32 · hidden_states 32×2048 bfloat16 · num_expert_group=1 · output 32×2048 bfloat16 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · w_down 128×2048×768 bfloat16 · w_gate_up 128×1536×2048 bfloat16 | 3.052e-05 | staged | 672.108 | 97.437% | +7.437 |

## 提交者的分析与经验

### 优化原理

保留路由选择与偏置语义。单 token 使用独立的专家计算和归约路径，256 条路由的解码使用并行计数稳定排列。GPT-OSS 预填充调整专家遍历顺序，优先复用最近写回的数据。DeepSeek 分组预填充和 Kimi 预填充保留分阶段矩阵乘，避免统一套用融合路径。

### 实测结果

R35 重启复测通过全部 12 例，平均 MBU 为 90.1030%，6 例达到 90%。`qwen3-30b-decode-b32-bfloat16` 为 97.4365%，`kimi-k2-prefill-bfloat16` 为 78.9557%。公开版开发起点为 82.6497%，跨轮提高约 7.45 个百分点，不能将全部变化归因于某一项优化。

### 局限与回退

`qwen3-30b-decode-b1-bfloat16` 为 87.7682%，小输入下发射及路由的固定开销占比较高。原记录的 backend 为 `unknown`，仅预热轨迹显示 `run_single_token`，保留原始标记。R34 和 R35 平均 MBU 分别只高出目标约 0.07 和 0.10 个百分点。未锁频，宿主机独占情况未核实。

### 下一步

在保持路由种子、活跃专家数量和正确性一致的条件下，对分组预填充分桶测量。先核实单 token 正式计时路径，再按验收环境复测全部 12 例，关注均值是否稳定过线。
