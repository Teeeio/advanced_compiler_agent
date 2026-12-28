# FusedMoESharedExpertFwdOp

[项目进度](../README.md) · [提交材料 0434f6b3](https://github.com/Teeeio/advanced_compiler_agent/tree/0434f6b315cfe44e9ba2000f599f8190f13b9988/operators/FusedMoESharedExpertFwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 23 例待验证，尚无正确性或性能结论。

**历史参考**　旧版 23 条记录平均 MBU 90.4641%，不计入本轮成绩。

**下一步**　先核对第七轮实际加载的整条调用链。在新环境记录每例真实活跃专家数、全部输出及计时。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。旧仓 43376c19，当前清单 23 例均待复验。

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### DeepSeek-V3 · 共 8 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-grouped-t1-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 1×256 float32 · hidden_states 1×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 1×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 1×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t128-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 128×256 float32 · hidden_states 128×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 128×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 128×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t2048-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 2048×256 float32 · hidden_states 2048×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 2048×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 2048×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t32-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 32×256 float32 · hidden_states 32×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 32×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 32×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t32-float16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 32×256 float32 · hidden_states 32×7168 float16 · num_expert_group=8 · renormalize=True · routed_output 32×7168 float16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 32×7168 float16 · shared_w_down 7168×2048 float16 · shared_w_gate_up 4096×7168 float16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t4096-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 4096×256 float32 · hidden_states 4096×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 4096×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 4096×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t512-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 512×256 float32 · hidden_states 512×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 512×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 512×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t64-bfloat16` | activation=silu_and_mul · correction_bias 256 float32 · gating_output 64×256 float32 · hidden_states 64×7168 bfloat16 · num_expert_group=8 · renormalize=True · routed_output 64×7168 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 64×7168 bfloat16 · shared_w_down 7168×2048 bfloat16 · shared_w_gate_up 4096×7168 bfloat16 · top_k=8 · topk_group=4 · tp_rank=0 · tp_size=1 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |

### GLM-4.5 · 共 7 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `glm45-t1-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 1×160 float32 · hidden_states 1×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 1×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 1×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | — | 未提交 | — | — | — |
| `glm45-t128-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 128×160 float32 · hidden_states 128×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 128×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 128×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | — | 未提交 | — | — | — |
| `glm45-t2048-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 2048×160 float32 · hidden_states 2048×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 2048×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 2048×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | — | 未提交 | — | — | — |
| `glm45-t32-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 32×160 float32 · hidden_states 32×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 32×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 32×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | — | 未提交 | — | — | — |
| `glm45-t4096-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 4096×160 float32 · hidden_states 4096×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 4096×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 4096×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | — | 未提交 | — | — | — |
| `glm45-t512-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 512×160 float32 · hidden_states 512×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 512×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 512×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | — | 未提交 | — | — | — |
| `glm45-t64-bfloat16` | activation=silu_and_mul · correction_bias 160 float32 · gating_output 64×160 float32 · hidden_states 64×5120 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 64×5120 bfloat16 · routed_scaling_factor=2.5 · scoring_func=sigmoid · shared_output 64×5120 bfloat16 · shared_w_down 5120×1536 bfloat16 · shared_w_gate_up 3072×5120 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 160×5120×1536 bfloat16 · w_gate_up 160×3072×5120 bfloat16 | — | 未提交 | — | — | — |

### Kimi K2 · 共 7 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-t1-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 1×384 float32 · hidden_states 1×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 1×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 1×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-t128-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 128×384 float32 · hidden_states 128×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 128×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 128×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-t2048-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 2048×384 float32 · hidden_states 2048×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 2048×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 2048×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-t32-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 32×384 float32 · hidden_states 32×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 32×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 32×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-t4096-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 4096×384 float32 · hidden_states 4096×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 4096×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 4096×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 512×384 float32 · hidden_states 512×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 512×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 512×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `kimi-k2-t64-bfloat16` | activation=silu_and_mul · correction_bias 384 float32 · gating_output 64×384 float32 · hidden_states 64×7168 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 64×7168 bfloat16 · routed_scaling_factor=2.827 · scoring_func=sigmoid · shared_output 64×7168 bfloat16 · shared_w_down 7168×18432 bfloat16 · shared_w_gate_up 36864×7168 bfloat16 · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 384×7168×2048 bfloat16 · w_gate_up 384×4096×7168 bfloat16 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t512-bfloat16` | activation=silu_and_mul · gating_output 512×128 float32 · hidden_states 512×4096 bfloat16 · num_expert_group=1 · renormalize=True · routed_output 512×4096 bfloat16 · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · tp_rank=0 · tp_size=1 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### FusedMoESharedExpertFwdOp · 迁移经验

### 优化原理

避免为小批量重复物化权重，将 SiLU 融入共享专家尾部。第七轮用核分区与异步流重叠共享和路由专家的工作。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/FusedMoESharedExpertFwdOp/perf/perf_records.jsonl)，旧版 23 条记录的 MBU 均值为 90.4641%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `ds-v3-grouped-t1-bfloat16` | 529.1780 | 93.6321 | 同名待核 |
| `ds-v3-grouped-t128-bfloat16` | 8136.8480 | 99.4969 | 同名待核 |
| `ds-v3-grouped-t2048-bfloat16` | 13146.8840 | 84.5939 | 同名待核 |
| `ds-v3-grouped-t32-bfloat16` | 5875.1590 | 100.2740 | 同名待核 |
| `ds-v3-grouped-t32-float16` | 5875.3400 | 100.2709 | 同名待核 |
| `ds-v3-grouped-t4096-bfloat16` | 17201.8510 | 71.7009 | 同名待核 |
| `ds-v3-grouped-t512-bfloat16` | 10450.5160 | 96.5338 | 同名待核 |
| `ds-v3-grouped-t64-bfloat16` | 6949.7130 | 99.8328 | 同名待核 |
| `glm45-t1-bfloat16` | 290.2600 | 91.4494 | 同名待核 |
| `glm45-t128-bfloat16` | 3176.2290 | 97.5712 | 同名待核 |
| `glm45-t2048-bfloat16` | 5578.7020 | 75.2577 | 同名待核 |
| `glm45-t32-bfloat16` | 2281.1190 | 98.2833 | 同名待核 |
| `glm45-t4096-bfloat16` | 7607.1220 | 59.2072 | 同名待核 |
| `glm45-t512-bfloat16` | 4126.2870 | 92.4415 | 同名待核 |
| `glm45-t64-bfloat16` | 2629.2950 | 98.7519 | 同名待核 |
| `kimi-k2-t1-bfloat16` | 965.7650 | 96.9058 | 同名待核 |
| `kimi-k2-t128-bfloat16` | 9511.4960 | 99.0081 | 同名待核 |
| `kimi-k2-t2048-bfloat16` | 18185.0800 | 80.8376 | 同名待核 |
| `kimi-k2-t32-bfloat16` | 6367.9650 | 100.2945 | 同名待核 |
| `kimi-k2-t4096-bfloat16` | 26552.7780 | 59.1021 | 同名待核 |
| `kimi-k2-t512-bfloat16` | 13095.8440 | 93.4297 | 同名待核 |
| `kimi-k2-t64-bfloat16` | 8003.7800 | 99.7537 | 同名待核 |
| `qwen3-235b-t512-bfloat16` | 3286.7990 | 92.0441 | 同名待核 |

### 局限与回退

历史实现摘要为 65 位，不改写原摘要。尚缺同批输入的逐例 active_experts 及完整输出校验。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

先核对第七轮实际加载的整条调用链。在新环境记录每例真实活跃专家数、全部输出及计时。
