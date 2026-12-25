# PagedKVCacheGatherFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/PagedKVCacheGatherFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 guoyihua · 7 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py PagedKVCacheGatherFwdOp --describe`


### DeepSeek-V3 · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-chunk-fp8-float8_e4m3fn-bfloat16` | block_table 8×256 int32 · cache 2048×64×576 float8_e4m3fn · cu_seq_lens 9 int32 · dst 131072×576 bfloat16 · out_dtype=bfloat16 · scale 1 float32 | — | 未提交 | — | — | — |
| `ds-v3-mixed-bfloat16` | block_table 6×1024 int32 · cache 6144×64×576 bfloat16 · cu_seq_lens 7 int32 · dst 129024×576 bfloat16 | — | 未提交 | — | — | — |

### 通用场景 · 0/5 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-cp-bfloat16` | block_table 8×512 int32 · cache 4096×16×8×128 bfloat16 · cu_seq_lens 9 int32 · dst 32768×8×128 bfloat16 · seq_starts 8 int32 | — | 未提交 | — | — | — |
| `llama-cp-unaligned-bfloat16` | block_table 2×64 int32 · cache 128×16×8×128 bfloat16 · cu_seq_lens 3 int32 · dst 1024×8×128 bfloat16 · seq_starts 2 int32 | — | 未提交 | — | — | — |
| `mla-b256-bfloat16` | block_table 256×8 int32 · cache 2048×64×576 bfloat16 · cu_seq_lens 257 int32 · dst 131072×576 bfloat16 | — | 未提交 | — | — | — |
| `mla-chunk-fp8-fp16-float8_e4m3fn-float16` | block_table 2×128 int32 · cache 256×64×576 float8_e4m3fn · cu_seq_lens 3 int32 · dst 8192×576 float16 · out_dtype=float16 · scale 1 float32 · seq_starts 2 int32 | — | 未提交 | — | — | — |
| `mla-small-float16` | block_table 2×4 int32 · cache 8×64×576 float16 · cu_seq_lens 3 int32 · dst 31×576 float16 | — | 未提交 | — | — | — |
