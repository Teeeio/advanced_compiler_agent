# FusedMoESharedExpertFwdOp

[项目进度](../README.md) · [提交材料 dcba437a](https://github.com/Teeeio/advanced_compiler_agent/tree/dcba437ae47fb1788309d0ea206b798aa83eed0a/operators/FusedMoESharedExpertFwdOp/submission) · 2026-12-28

[![FusedMoESharedExpertFwdOp · MBU 与用例覆盖](../versions/FusedMoESharedExpertFwdOp/dcba437ae47fb1788309d0ea206b798aa83eed0a.svg)](../versions/FusedMoESharedExpertFwdOp/dcba437ae47fb1788309d0ea206b798aa83eed0a.svg)

**自动摘录**　本轮　长序列路由专家按负载交错分配，复用权重块 · 下一步　复核长序列分组矩阵乘的波动、不同专家分布及锁频独占条件

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 wangsicheng · AscendNPU-IR

**本轮验证**　共 23 例，正确性通过 23 例。

**平均 MBU 90.226%**，相对 90% 目标的余量为 0.226 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 23 例中，16 例的 MBU 达到 90%。最低的两例依次为 `glm45-t4096-bfloat16`（60.775%）、`kimi-k2-t4096-bfloat16`（61.559%）。

**下一步**　复核长序列分组矩阵乘的波动、不同专家分布及锁频独占条件。

**提交说明**　长序列路由专家按负载交错分配，复用权重块。全量 23 例正确，平均 MBU 90.2264%。950PR 开发实测，未锁频。

[本路线历史最佳 90.226%](https://github.com/Teeeio/advanced_compiler_agent/commit/dcba437ae47fb1788309d0ea206b798aa83eed0a)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 8/8 · MBU 93.181%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-grouped-t1-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 1×256 float32 · hidden_states 1×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 1×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 1×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0002441 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'unfused', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 543.939 | 91.091% | +1.091 |
| `ds-v3-grouped-t128-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 128×256 float32 · hidden_states 128×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 128×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 128×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0004883 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'unfused', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 8112.670 | 99.793% | +9.793 |
| `ds-v3-grouped-t2048-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 2048×256 float32 · hidden_states 2048×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 2048×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 2048×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0004883 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 13185.635 | 84.345% | -5.655 |
| `ds-v3-grouped-t32-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 32×256 float32 · hidden_states 32×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 32×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 32×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0002441 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'unfused', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 5890.136 | 100.019% | +10.019 |
| `ds-v3-grouped-t32-float16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 32×256 float32 · hidden_states 32×7168 float16 · num_expert_group=8 · renormalize=True · routed_output 32×7168 float16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 32×7168 float16 · shared_w_down 7168×2048 float16 · shared_w_gate_up 4096×7168 float16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | 3.052e-05 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'unfused', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 5890.899 | 100.006% | +10.006 |
| `ds-v3-grouped-t4096-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 4096×256 float32 · hidden_states 4096×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 4096×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 4096×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0004883 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 16606.617 | 74.271% | -15.729 |
| `ds-v3-grouped-t512-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 512×256 float32 · hidden_states 512×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 512×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 512×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0002441 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 10483.733 | 96.228% | +6.228 |
| `ds-v3-grouped-t64-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 64×256 float32 · hidden_states 64×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 64×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 64×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 0.0004883 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'unfused', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 6959.367 | 99.694% | +9.694 |

### GLM-4.5 · 性能已测 7/7 · MBU 86.552%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `glm45-t1-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 1×160 float32 · hidden_states 1×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 1×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 1×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | 0.0001221 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 304.304 | 87.229% | -2.771 |
| `glm45-t128-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 128×160 float32 · hidden_states 128×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 128×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 128×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | 0.0002441 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 3206.853 | 96.639% | +6.639 |
| `glm45-t2048-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 2048×160 float32 · hidden_states 2048×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 2048×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 2048×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | 0.0002441 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 5624.067 | 74.651% | -15.349 |
| `glm45-t32-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 32×160 float32 · hidden_states 32×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 32×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 32×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | 0.0001221 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 2294.023 | 97.730% | +7.730 |
| `glm45-t4096-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 4096×160 float32 · hidden_states 4096×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 4096×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 4096×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | 0.0002441 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 7410.908 | 60.775% | -29.225 |
| `glm45-t512-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 512×160 float32 · hidden_states 512×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 512×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 512×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | 0.0002441 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 4211.816 | 90.564% | +0.564 |
| `glm45-t64-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 64×160 float32 · hidden_states 64×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 64×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 64×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | 0.0002441 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 2641.997 | 98.277% | +8.277 |

### Kimi K2 · 性能已测 7/7 · MBU 89.684%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-t1-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 1×384 float32 · hidden_states 1×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 1×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 1×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | 0.0004883 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 981.006 | 95.400% | +5.400 |
| `kimi-k2-t128-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 128×384 float32 · hidden_states 128×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 128×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 128×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | 0.0009766 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 9477.627 | 99.362% | +9.362 |
| `kimi-k2-t2048-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 2048×384 float32 · hidden_states 2048×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 2048×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 2048×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | 0.0009766 | ['FusedMoESharedExpertFwdOp', '_run_split_overlap', 'SharedExpertMLPFwdOp', 'FusedMoEExpertsFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 18927.580 | 77.666% | -12.334 |
| `kimi-k2-t32-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 32×384 float32 · hidden_states 32×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 32×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 32×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | 0.0009766 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 6375.966 | 100.169% | +10.169 |
| `kimi-k2-t4096-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 4096×384 float32 · hidden_states 4096×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 4096×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 4096×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | 0.0009766 | ['FusedMoESharedExpertFwdOp', '_run_split_overlap', 'SharedExpertMLPFwdOp', 'FusedMoEExpertsFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 25492.982 | 61.559% | -28.441 |
| `kimi-k2-t512-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 512×384 float32 · hidden_states 512×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 512×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 512×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | 0.0009766 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 13073.171 | 93.592% | +3.592 |
| `kimi-k2-t64-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 64×384 float32 · hidden_states 64×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 64×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 64×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | 0.0009766 | ['FusedMoESharedExpertFwdOp', 'SharedExpertMLPFwdOp', 'AscendSharedExpertMLPKernel', 'gated', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 7981.001 | 100.038% | +10.038 |

### Qwen3-235B · 性能已测 1/1 · MBU 96.106%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t512-bfloat16` | activation=silu_and_mul · gating_output 512×128 float32 · hidden_states 512×4096 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 512×4096 bfloat16 · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | 6.104e-05 | ['FusedMoESharedExpertFwdOp', 'FusedMoEExpertsFwdOp', 'AscendMoEGroupedGemmKernel', 'AscendMoEGroupedGemmKernel'] | 3147.881 | 96.106% | +6.106 |

## 提交者的分析与经验

### SharedExpert 负载调度

### 优化原理
先按 L0 容量选择缓冲深度，修复 ds-v3-grouped-t4096-bfloat16 原候选越界。在 6 个大批量 BF16 用例中采用 256 × 256 × 256 分块。需要多个行块的专家与其他专家交错执行，相同权重列块优先复用。保留原共享分支核数和其他用例的路径。

### 实测结果
长序列路由专家按负载交错分配，复用权重块。全量 23 例正确，平均 MBU 90.2264%。950PR 开发实测，未锁频。

| 用例 | 正确性 | 设备均值 μs | MBU |
|---|---|---:|---:|
| kimi-k2-t1-bfloat16 | 通过 | 981.006 | 95.400% |
| kimi-k2-t32-bfloat16 | 通过 | 6375.966 | 100.169% |
| kimi-k2-t64-bfloat16 | 通过 | 7981.001 | 100.038% |
| kimi-k2-t128-bfloat16 | 通过 | 9477.627 | 99.362% |
| kimi-k2-t512-bfloat16 | 通过 | 13073.171 | 93.592% |
| kimi-k2-t2048-bfloat16 | 通过 | 18927.580 | 77.666% |
| kimi-k2-t4096-bfloat16 | 通过 | 25492.982 | 61.559% |
| ds-v3-grouped-t1-bfloat16 | 通过 | 543.939 | 91.091% |
| ds-v3-grouped-t32-bfloat16 | 通过 | 5890.136 | 100.019% |
| ds-v3-grouped-t32-float16 | 通过 | 5890.899 | 100.006% |
| ds-v3-grouped-t64-bfloat16 | 通过 | 6959.367 | 99.694% |
| ds-v3-grouped-t128-bfloat16 | 通过 | 8112.670 | 99.793% |
| ds-v3-grouped-t512-bfloat16 | 通过 | 10483.733 | 96.228% |
| ds-v3-grouped-t2048-bfloat16 | 通过 | 13185.635 | 84.345% |
| ds-v3-grouped-t4096-bfloat16 | 通过 | 16606.617 | 74.271% |
| glm45-t1-bfloat16 | 通过 | 304.304 | 87.229% |
| glm45-t32-bfloat16 | 通过 | 2294.023 | 97.730% |
| glm45-t64-bfloat16 | 通过 | 2641.997 | 98.277% |
| glm45-t128-bfloat16 | 通过 | 3206.853 | 96.639% |
| glm45-t512-bfloat16 | 通过 | 4211.816 | 90.564% |
| glm45-t2048-bfloat16 | 通过 | 5624.067 | 74.651% |
| glm45-t4096-bfloat16 | 通过 | 7410.908 | 60.775% |
| qwen3-235b-t512-bfloat16 | 通过 | 3147.881 | 96.106% |

### 局限与回退
修复版均值 86.8504%，本轮提升 3.3760 个百分点。两轮驱动相同、卡位不同，输入种子与激活专家一致。仅对匹配的 BF16 不等长专家分组启用新调度，六个长序列用例均有提升，其余 17 例合计使全量均值下降 0.023 个百分点。

例如 glm45-t2048-bfloat16 的设备忙时从 7.334 ms 降至 5.624 ms，MBU 从 57.247% 升至 74.651%。kimi-k2-t4096-bfloat16 的路由 gate-up 从 22.062 ms 降至 15.902 ms。依照启动顺序和 FFTS 记录拆解，六例该阶段均值之和下降 24.45%。未单独测得缓存命中率。

备用环境驱动 25.7.rc1.6 上进一步调整双流核数和 GLM 分块后，六例筛选均值从 72.169% 回退到 66.434%，未采用。该组筛选不计入全量成绩。四例按声明字节计算的 MBU 略高于 100%，原样保留。本轮超过目标 0.226 个百分点，未证明宿主独占，正式验收待复验。

### 下一步
复核长序列分组矩阵乘的波动、不同专家分布及锁频独占条件。
