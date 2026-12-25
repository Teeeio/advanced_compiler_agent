# FusedTopKFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/FusedTopKFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 duanyingjun · 17 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py FusedTopKFwdOp --describe`


### DeepSeek-V3 · 0/6 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-grouped-t1-bfloat16` | correction_bias 256 float32 · gating_output 1×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 1×8 int32 · topk_weights 1×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t32-bfloat16` | correction_bias 256 float32 · gating_output 32×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 32×8 int32 · topk_weights 32×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t4096-bfloat16` | correction_bias 256 float32 · gating_output 4096×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t64-bfloat16` | correction_bias 256 float32 · gating_output 64×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 64×8 int32 · topk_weights 64×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t64-float16` | correction_bias 256 float32 · gating_output 64×256 float16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 64×8 int32 · topk_weights 64×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t64-float32` | correction_bias 256 float32 · gating_output 64×256 float32 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 64×8 int32 · topk_weights 64×8 float32 | — | 未提交 | — | — | — |

### Kimi K2 · 0/6 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-t32-bfloat16` | gating_output 32×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 32×8 int32 · topk_weights 32×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t4096-bfloat16` | gating_output 4096×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bfloat16` | gating_output 512×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bias-bfloat16` | correction_bias 384 float32 · gating_output 512×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bias-float16` | correction_bias 384 float32 · gating_output 512×384 float16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bias-float32` | correction_bias 384 float32 · gating_output 512×384 float32 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/5 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t32-bfloat16` | gating_output 32×128 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 32×8 int32 · topk_weights 32×8 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-t4096-bfloat16` | gating_output 4096×128 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-t512-bfloat16` | gating_output 512×128 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-t512-float16` | gating_output 512×128 float16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-t512-float32` | gating_output 512×128 float32 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
