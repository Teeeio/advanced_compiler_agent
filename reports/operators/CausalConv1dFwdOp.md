# CausalConv1dFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/CausalConv1dFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 guoyihua · 5 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py CausalConv1dFwdOp --describe`


### 通用场景 · 0/5 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-2.7b-pf4k-nost-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 4×5376×3 bfloat16 · cu_seqlens 5 int32 · output 4096×5376 bfloat16 · weight 5376×4 bfloat16 · x 4096×5376 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-2.7b-prefill-32k-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 8×5376×3 bfloat16 · cu_seqlens 9 int32 · has_initial_state 8 bool · output 32768×5376 bfloat16 · weight 5376×4 bfloat16 · x 32768×5376 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-2.7b-prefill-4k-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 4×5376×3 bfloat16 · cu_seqlens 5 int32 · has_initial_state 4 bool · output 4096×5376 bfloat16 · weight 5376×4 bfloat16 · x 4096×5376 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-next-pf4k-ragged-float16` | activation=silu · conv_state 4×8192×3 float16 · cu_seqlens 5 int32 · has_initial_state 4 bool · output 4096×8192 float16 · weight 8192×4 float16 · x 4096×8192 float16 | — | 未提交 | — | — | — |
| `qwen3-next-prefill-32k-float16` | activation=silu · conv_state 4×8192×3 float16 · cu_seqlens 5 int32 · has_initial_state 4 bool · output 32768×8192 float16 · weight 8192×4 float16 · x 32768×8192 float16 | — | 未提交 | — | — | — |
