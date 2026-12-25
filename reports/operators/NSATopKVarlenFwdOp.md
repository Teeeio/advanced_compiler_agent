# NSATopKVarlenFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/NSATopKVarlenFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 duanyingjun · 10 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py NSATopKVarlenFwdOp --describe`


### 通用场景 · 0/10 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-4x1k-bfloat16` | block_indices 4096×2×16 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 128×2×128 bfloat16 · offsets 5 int32 · q 4096×32×128 bfloat16 · scale=1.0 · selected_block_num=16 · token_indices 4096×2 int32 | — | 未提交 | — | — | — |
| `prefill-4x1k-float16` | block_indices 4096×2×16 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 128×2×128 float16 · offsets 5 int32 · q 4096×32×128 float16 · scale=1.0 · selected_block_num=16 · token_indices 4096×2 int32 | — | 未提交 | — | — | — |
| `prefill-8x1k-bfloat16` | block_indices 8192×2×16 int32 · bs=32 · chunk_offsets 9 int32 · k_cmp 256×2×128 bfloat16 · offsets 9 int32 · q 8192×32×128 bfloat16 · scale=1.0 · selected_block_num=16 · token_indices 8192×2 int32 | — | 未提交 | — | — | — |
| `prefill-8x1k-float16` | block_indices 8192×2×16 int32 · bs=32 · chunk_offsets 9 int32 · k_cmp 256×2×128 float16 · offsets 9 int32 · q 8192×32×128 float16 · scale=1.0 · selected_block_num=16 · token_indices 8192×2 int32 | — | 未提交 | — | — | — |
| `prefill-long-context-bfloat16` | block_indices 16384×2×32 int32 · bs=64 · chunk_offsets 2 int32 · k_cmp 256×2×128 bfloat16 · offsets 2 int32 · q 16384×32×128 bfloat16 · scale=0.08838834764831845 · selected_block_num=32 · token_indices 16384×2 int32 | — | 未提交 | — | — | — |
| `prefill-long-context-float16` | block_indices 16384×2×32 int32 · bs=64 · chunk_offsets 2 int32 · k_cmp 256×2×128 float16 · offsets 2 int32 · q 16384×32×128 float16 · scale=0.08838834764831845 · selected_block_num=32 · token_indices 16384×2 int32 | — | 未提交 | — | — | — |
| `prefill-ragged-bfloat16` | block_indices 5153×2×16 int32 · bs=32 · chunk_offsets 4 int32 · k_cmp 163×2×128 bfloat16 · offsets 4 int32 · q 5153×32×128 bfloat16 · scale=0.08838834764831845 · selected_block_num=16 · token_indices 5153×2 int32 | — | 未提交 | — | — | — |
| `prefill-ragged-float16` | block_indices 5153×2×16 int32 · bs=32 · chunk_offsets 4 int32 · k_cmp 163×2×128 float16 · offsets 4 int32 · q 5153×32×128 float16 · scale=0.08838834764831845 · selected_block_num=16 · token_indices 5153×2 int32 | — | 未提交 | — | — | — |
| `prefill-wide-gqa-bfloat16` | block_indices 8192×2×8 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 256×2×64 bfloat16 · offsets 5 int32 · q 8192×64×64 bfloat16 · scale=0.125 · selected_block_num=8 · token_indices 8192×2 int32 | — | 未提交 | — | — | — |
| `prefill-wide-gqa-float16` | block_indices 8192×2×8 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 256×2×64 float16 · offsets 5 int32 · q 8192×64×64 float16 · scale=0.125 · selected_block_num=8 · token_indices 8192×2 int32 | — | 未提交 | — | — | — |
