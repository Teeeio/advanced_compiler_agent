# NSACompressedVarlenFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/NSACompressedVarlenFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 liqianrui · 3 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py NSACompressedVarlenFwdOp --describe`


### 通用场景 · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-4x1k-float16` | bs=32 · chunk_offsets 5 int32 · k_cmp 128×2×128 float16 · lse 4096×32 float16 · o 4096×32×128 float16 · offsets 5 int32 · q 4096×32×128 float16 · scale=0.08838834764831845 · token_indices 4096×2 int32 · v_cmp 128×2×128 float16 | — | 未提交 | — | — | — |
| `prefill-8x1k-float16` | bs=32 · chunk_offsets 9 int32 · k_cmp 256×2×128 float16 · lse 8192×32 float16 · o 8192×32×128 float16 · offsets 9 int32 · q 8192×32×128 float16 · scale=0.08838834764831845 · token_indices 8192×2 int32 · v_cmp 256×2×128 float16 | — | 未提交 | — | — | — |
| `prefill-ragged-bfloat16` | bs=32 · chunk_offsets 3 int32 · k_cmp 33×2×128 bfloat16 · lse 1024×32 bfloat16 · o 1024×32×128 bfloat16 · offsets 3 int32 · q 1024×32×128 bfloat16 · scale=0.08838834764831845 · token_indices 1024×2 int32 · v_cmp 33×2×128 bfloat16 | — | 未提交 | — | — | — |
