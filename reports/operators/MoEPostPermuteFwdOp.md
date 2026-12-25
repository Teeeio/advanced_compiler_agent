# MoEPostPermuteFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MoEPostPermuteFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lihang · 9 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MoEPostPermuteFwdOp --describe`


### 通用场景 · 0/6 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-t32-bfloat16` | expert_output 64×128 bfloat16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 32×128 bfloat16 · topk_weights 32×2 float32 | — | 未提交 | — | — | — |
| `decode-t32-bfloat16-bfloat16` | expert_output 64×128 bfloat16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · out_dtype=bfloat16 · output 32×128 bfloat16 · topk_weights 32×2 float32 | — | 未提交 | — | — | — |
| `decode-t32-float16` | expert_output 64×128 float16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 32×128 float16 · topk_weights 32×2 float32 | — | 未提交 | — | — | — |
| `decode-t32-float16-float16` | expert_output 64×128 float16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · out_dtype=float16 · output 32×128 float16 · topk_weights 32×2 float32 | — | 未提交 | — | — | — |
| `prefill-t512-bfloat16` | expert_output 1024×128 bfloat16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 512×128 bfloat16 · topk_weights 512×2 float32 | — | 未提交 | — | — | — |
| `prefill-t512-float16` | expert_output 1024×128 float16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 512×128 float16 · topk_weights 512×2 float32 | — | 未提交 | — | — | — |

### DeepSeek-V3 · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-ep8-t100-bfloat16` | expert_output 800×7168 bfloat16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 100×7168 bfloat16 · topk_weights 100×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-ep8-t100-float16` | expert_output 800×7168 float16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 100×7168 float16 · topk_weights 100×8 float32 | — | 未提交 | — | — | — |

### Qwen3-30B · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-30b-ep8-b1-bfloat16` | expert_output 8×2048 bfloat16 · inverse_indices 8 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 1×2048 bfloat16 · topk_weights 1×8 float32 | — | 未提交 | — | — | — |
