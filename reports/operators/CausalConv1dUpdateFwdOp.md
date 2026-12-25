# CausalConv1dUpdateFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/CausalConv1dUpdateFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 fanfangfei · 4 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py CausalConv1dUpdateFwdOp --describe`


### 通用场景 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-2.7b-decode-b1-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 1×5376×3 bfloat16 · output 1×5376 bfloat16 · weight 5376×4 bfloat16 · x 1×5376 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-2.7b-decode-b256-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 256×5376×3 bfloat16 · output 256×5376 bfloat16 · weight 5376×4 bfloat16 · x 256×5376 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-2.7b-decode-b64-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 64×5376×3 bfloat16 · output 64×5376 bfloat16 · weight 5376×4 bfloat16 · x 64×5376 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-next-decode-b64-float16` | activation=silu · conv_state 64×8192×3 float16 · output 64×8192 float16 · weight 8192×4 float16 · x 64×8192 float16 | — | 未提交 | — | — | — |
