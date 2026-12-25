# MLAVarlenFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MLAVarlenFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lihang · 4 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MLAVarlenFwdOp --describe`


### DeepSeek-V3 · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-8x4k-bfloat16` | cu_seqlens 9 int32 · is_causal=True · k_nope 32768×128×128 bfloat16 · k_pe 32768×64 bfloat16 · lse 32768×128 float32 · o 32768×128×128 bfloat16 · q 32768×128×192 bfloat16 · v 32768×128×128 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-8x4k-float16` | cu_seqlens 9 int32 · is_causal=True · k_nope 32768×128×128 float16 · k_pe 32768×64 float16 · lse 32768×128 float32 · o 32768×128×128 float16 · q 32768×128×192 float16 · v 32768×128×128 float16 | — | 未提交 | — | — | — |
| `ds-v3-mixed-bfloat16` | cu_seqlens 7 int32 · is_causal=True · k_nope 32256×128×128 bfloat16 · k_pe 32256×64 bfloat16 · lse 32256×128 float32 · o 32256×128×128 bfloat16 · q 32256×128×192 bfloat16 · v 32256×128×128 bfloat16 | — | 未提交 | — | — | — |

### Kimi K2 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-4x8k-bfloat16` | cu_seqlens 5 int32 · is_causal=True · k_nope 32768×64×128 bfloat16 · k_pe 32768×64 bfloat16 · lse 32768×64 float32 · o 32768×64×128 bfloat16 · q 32768×64×192 bfloat16 · v 32768×64×128 bfloat16 | — | 未提交 | — | — | — |
