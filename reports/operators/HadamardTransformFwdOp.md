# HadamardTransformFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/HadamardTransformFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 wangyikang · 7 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py HadamardTransformFwdOp --describe`


### 通用场景 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-decode-bfloat16` | base_order=1 · output 64×8192 bfloat16 · x 64×8192 bfloat16 | — | 未提交 | — | — | — |
| `llama-70b-prefill-bfloat16` | base_order=1 · output 4096×8192 bfloat16 · x 4096×8192 bfloat16 | — | 未提交 | — | — | — |
| `llama3-head-dim-bfloat16` | base_order=1 · output 262144×128 bfloat16 · x 262144×128 bfloat16 | — | 未提交 | — | — | — |
| `non-pow2-order20-bfloat16` | base_order=20 · output 2048×2560 bfloat16 · x 2048×2560 bfloat16 | — | 未提交 | — | — | — |

### Llama 8B · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-decode-bfloat16` | base_order=1 · output 64×4096 bfloat16 · x 64×4096 bfloat16 | — | 未提交 | — | — | — |
| `llama-8b-prefill-bfloat16` | base_order=1 · output 4096×4096 bfloat16 · x 4096×4096 bfloat16 | — | 未提交 | — | — | — |
| `llama-8b-prefill-float16` | base_order=1 · output 4096×4096 float16 · x 4096×4096 float16 | — | 未提交 | — | — | — |
