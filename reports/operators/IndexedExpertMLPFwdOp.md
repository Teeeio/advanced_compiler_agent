# IndexedExpertMLPFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/IndexedExpertMLPFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lihang · 8 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py IndexedExpertMLPFwdOp --describe`


### DeepSeek-V3 · 0/6 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-t1-bfloat16` | hidden_states 1×7168 bfloat16 · output 1×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 1×8 int32 · topk_weights 1×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-t1-float16` | hidden_states 1×7168 float16 · output 1×7168 float16 · routed_scaling_factor=1.0 · topk_ids 1×8 int32 · topk_weights 1×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | — | 未提交 | — | — | — |
| `ds-v3-t32-bfloat16` | hidden_states 32×7168 bfloat16 · output 32×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-t32-float16` | hidden_states 32×7168 float16 · output 32×7168 float16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | — | 未提交 | — | — | — |
| `ds-v3-t64-bfloat16` | hidden_states 64×7168 bfloat16 · output 64×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 64×8 int32 · topk_weights 64×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-t64-float16` | hidden_states 64×7168 float16 · output 64×7168 float16 · routed_scaling_factor=1.0 · topk_ids 64×8 int32 · topk_weights 64×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t32-bfloat16` | hidden_states 32×4096 bfloat16 · output 32×4096 bfloat16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-t32-float16` | hidden_states 32×4096 float16 · output 32×4096 float16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | — | 未提交 | — | — | — |
