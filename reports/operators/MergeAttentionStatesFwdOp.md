# MergeAttentionStatesFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MergeAttentionStatesFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 fanfangfei · 5 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MergeAttentionStatesFwdOp --describe`


### DeepSeek-V3 · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-chunked-prefill-bfloat16` | s 8192×128 float32 · s_a 8192×128 float32 · s_b 8192×128 float32 · v 8192×128×128 bfloat16 · v_a 8192×128×128 bfloat16 · v_b 8192×128×128 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-chunked-prefill-float16` | s 8192×128 float32 · s_a 8192×128 float32 · s_b 8192×128 float32 · v 8192×128×128 float16 · v_a 8192×128×128 float16 · v_b 8192×128×128 float16 | — | 未提交 | — | — | — |

### 通用场景 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-cascade-bfloat16` | s 4096×64 float32 · s_a 4096×64 float32 · s_b 4096×64 float32 · v 4096×64×128 bfloat16 · v_a 4096×64×128 bfloat16 · v_b 4096×64×128 bfloat16 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-dcp-bfloat16` | s 256×64 float32 · s_a 256×64 float32 · s_b 256×64 float32 · v 256×64×128 bfloat16 · v_a 256×64×128 bfloat16 · v_b 256×64×128 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-dcp-ragged-float16` | s 1007×64 float32 · s_a 1007×64 float32 · s_b 1007×64 float32 · v 1007×64×128 float16 · v_a 1007×64×128 float16 · v_b 1007×64×128 float16 | — | 未提交 | — | — | — |
