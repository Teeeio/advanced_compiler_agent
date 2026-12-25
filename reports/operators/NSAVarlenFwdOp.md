# NSAVarlenFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/NSAVarlenFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 fanfangfei · 4 例 · 平均 MBU ≥ 50%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py NSAVarlenFwdOp --describe`


### 通用场景 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-2x4k-float16` | block_counts 8192×1 int32 · block_indices 8192×1×4 int32 · block_size=32 · is_causal=True · k 8192×1×64 float16 · o_slc 8192×16×64 float16 · offsets 3 int32 · q 8192×16×64 float16 · scale=0.1 · token_indices 8192×2 int32 · v 8192×1×64 float16 | — | 未提交 | — | — | — |
| `prefill-4x2k-float16` | block_counts 8192×1 int32 · block_indices 8192×1×1 int32 · block_size=32 · is_causal=True · k 8192×1×64 float16 · o_slc 8192×16×64 float16 · offsets 5 int32 · q 8192×16×64 float16 · scale=0.1 · token_indices 8192×2 int32 · v 8192×1×64 float16 | — | 未提交 | — | — | — |
| `prefill-noncausal-2x4k-float16` | block_counts 8190×1 int32 · block_indices 8190×1×4 int32 · block_size=32 · is_causal=False · k 8190×1×64 float16 · o_slc 8190×16×64 float16 · offsets 3 int32 · q 8190×16×64 float16 · scale=0.1 · token_indices 8190×2 int32 · v 8190×1×64 float16 | — | 未提交 | — | — | — |
| `prefill-ragged-bfloat16` | block_counts 1024×2 int32 · block_indices 1024×2×8 int32 · block_size=32 · is_causal=True · k 1024×2×128 bfloat16 · o_slc 1024×32×128 bfloat16 · offsets 3 int32 · q 1024×32×128 bfloat16 · scale=0.08838834764831845 · token_indices 1024×2 int32 · v 1024×2×128 bfloat16 | — | 未提交 | — | — | — |
