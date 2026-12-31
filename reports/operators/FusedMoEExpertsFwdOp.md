# FusedMoEExpertsFwdOp

[项目进度](../README.md) · [提交材料 469ec208](https://github.com/Teeeio/advanced_compiler_agent/tree/469ec2081540bbf1e011d36484a41c6e691820f7/operators/FusedMoEExpertsFwdOp/submission) · 2026-12-25

[![FusedMoEExpertsFwdOp · MBU 与用例覆盖](../versions/FusedMoEExpertsFwdOp/469ec2081540bbf1e011d36484a41c6e691820f7.svg)](../versions/FusedMoEExpertsFwdOp/469ec2081540bbf1e011d36484a41c6e691820f7.svg)

**自动摘录**　本轮　按活跃专家行数分桶，复用输入并融合下投影和加权归约 · 下一步　重点复核预填充及非均匀路由，补齐正式计时条件

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 wuzhipeng · AscendNPU-IR

**本轮验证**　共 11 例，正确性通过 11 例。

**平均 MBU 91.166%**，相对 90% 目标的余量为 1.166 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 11 例中，7 例的 MBU 达到 90%。最低的两例依次为 `qwen3-235b-prefill-float16`（73.929%）、`qwen3-235b-prefill-bfloat16`（74.002%）。

**下一步**　重点复核预填充及非均匀路由，补齐正式计时条件。

**提交说明**　按活跃专家行数分桶，复用输入并融合下投影和加权归约。R35 为重启后的全量开发复测。

[本路线历史最佳 91.166%](https://github.com/Teeeio/advanced_compiler_agent/commit/469ec2081540bbf1e011d36484a41c6e691820f7)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 4/4 · MBU 96.999%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-bfloat16` | activation=silu_and_mul · hidden_states 512×7168 bfloat16 · output 512×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 512×8 int32 · topk_weights 512×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0002441 | down_mega | 14110.259 | 99.942% | +9.942 |
| `ds-v3-decode-float16` | activation=silu_and_mul · hidden_states 512×7168 float16 · output 512×7168 float16 · routed_scaling_factor=1.0 · topk_ids 512×8 int32 · topk_weights 512×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | 3.052e-05 | down_mega | 14101.481 | 100.004% | +10.004 |
| `ds-v3-prefill-bfloat16` | activation=silu_and_mul · hidden_states 4096×7168 bfloat16 · output 4096×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0004883 | pre_down_mega | 15068.325 | 94.015% | +4.015 |
| `ds-v3-prefill-float16` | activation=silu_and_mul · hidden_states 4096×7168 float16 · output 4096×7168 float16 · routed_scaling_factor=1.0 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | 6.104e-05 | pre_down_mega | 15064.808 | 94.037% | +4.037 |

### GPT-OSS-120B · 性能已测 2/2 · MBU 91.036%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-decode-bfloat16` | activation=swigluoai · b_down 128×2880 bfloat16 · b_gate_up 128×5760 bfloat16 · hidden_states 64×2880 bfloat16 · output 64×2880 bfloat16 · routed_scaling_factor=1.0 · topk_ids 64×4 int32 · topk_weights 64×4 float32 · w_down 128×2880×2880 bfloat16 · w_gate_up 128×5760×2880 bfloat16 | 0.001953 | staged | 3579.205 | 97.377% | +7.377 |
| `gpt-oss-120b-prefill-bfloat16` | activation=swigluoai · b_down 128×2880 bfloat16 · b_gate_up 128×5760 bfloat16 · hidden_states 4096×2880 bfloat16 · output 4096×2880 bfloat16 · routed_scaling_factor=1.0 · topk_ids 4096×4 int32 · topk_weights 4096×4 float32 · w_down 128×2880×2880 bfloat16 · w_gate_up 128×5760×2880 bfloat16 | 0.003906 | down_mega | 4737.354 | 84.694% | -5.306 |

### GPT-OSS-20B · 性能已测 1/1 · MBU 88.295%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-20b-prefill-bfloat16` | activation=swigluoai · b_down 32×2880 bfloat16 · b_gate_up 32×5760 bfloat16 · hidden_states 1024×2880 bfloat16 · output 1024×2880 bfloat16 · routed_scaling_factor=1.0 · topk_ids 1024×4 int32 · topk_weights 1024×4 float32 · w_down 32×2880×2880 bfloat16 · w_gate_up 32×5760×2880 bfloat16 | 0.001953 | down_mega | 1136.045 | 88.295% | -1.705 |

### Qwen3-235B · 性能已测 4/4 · MBU 86.115%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-decode-bfloat16` | activation=silu_and_mul · hidden_states 512×4096 bfloat16 · output 512×4096 bfloat16 · routed_scaling_factor=1.0 · topk_ids 512×8 int32 · topk_weights 512×8 float32 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | 0.0001221 | down_mega | 3078.006 | 98.283% | +8.283 |
| `qwen3-235b-decode-float16` | activation=silu_and_mul · hidden_states 512×4096 float16 · output 512×4096 float16 · routed_scaling_factor=1.0 · topk_ids 512×8 int32 · topk_weights 512×8 float32 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | 1.526e-05 | down_mega | 3079.227 | 98.244% | +8.244 |
| `qwen3-235b-prefill-bfloat16` | activation=silu_and_mul · hidden_states 4096×4096 bfloat16 · output 4096×4096 bfloat16 · routed_scaling_factor=1.0 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | 0.0002441 | qwen3_order | 4137.733 | 74.002% | -15.998 |
| `qwen3-235b-prefill-float16` | activation=silu_and_mul · hidden_states 4096×4096 float16 · output 4096×4096 float16 · routed_scaling_factor=1.0 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | 3.052e-05 | qwen3_order | 4141.797 | 73.929% | -16.071 |

## 提交者的分析与经验

### 优化原理

按每个专家实际接收的行数分桶，分配门控投影和下投影的计算量。解码时融合下投影、路由还原和加权归约，减少中间张量的写回。预填充时由 Cube 复用输入块，Vector 在显式同步后读取结果，并保持 top-k 累加次序。

### 实测结果

R35 重启复测通过全部 11 例，平均 MBU 91.1656%，其中 7 例达到 90%。`ds-v3-prefill-float16` 使用 `pre_down_mega`，MBU 为 94.0365%。同形状的 BF16 为 94.0146%。公开版开发起点为 85.9831%，两轮差值约 5.18 个百分点，包含环境波动。

### 局限与回退

`qwen3-235b-prefill-float16` 的 MBU 只有 73.9294%，主要耗时仍集中在预填充矩阵核。`ds-v3-decode-float16` 按声明流量折算得到 100.0041%，保留原值供核对。这个指标不能直接反映 HBM 实际流量。未锁频，宿主机独占情况未核实。

### 下一步

单独比较 Qwen3 预填充的分块与输入复用，保持 Decode 路径不变。确认编译扩展生效后，在符合验收条件的 950PR 上复测同一版本的全部 11 例。
