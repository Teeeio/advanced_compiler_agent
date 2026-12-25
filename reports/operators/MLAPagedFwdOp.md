# MLAPagedFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MLAPagedFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 fanfangfei · 6 例 · 平均 MFU ≥ 80%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MLAPagedFwdOp --describe`


### DeepSeek-V3 · 0/5 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-32k-bfloat16-bfloat16` | block_table 64×512 int32 · cache_seqlens 64 int32 · is_causal=True · kv_cache 32768×64×576 bfloat16 · kv_lora_rank=512 · lse 64×1×128 float32 · o 64×1×128×512 bfloat16 · q 64×1×128×576 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-4k-bfloat16-bfloat16` | block_table 64×64 int32 · cache_seqlens 64 int32 · is_causal=True · kv_cache 4096×64×576 bfloat16 · kv_lora_rank=512 · lse 64×1×128 float32 · o 64×1×128×512 bfloat16 · q 64×1×128×576 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-4k-float16-float16` | block_table 64×64 int32 · cache_seqlens 64 int32 · is_causal=True · kv_cache 4096×64×576 float16 · kv_lora_rank=512 · lse 64×1×128 float32 · o 64×1×128×512 float16 · q 64×1×128×576 float16 | — | 未提交 | — | — | — |
| `ds-v3-mtp-bfloat16-bfloat16` | block_table 32×128 int32 · cache_seqlens 32 int32 · is_causal=True · kv_cache 4096×64×576 bfloat16 · kv_lora_rank=512 · lse 32×2×128 float32 · o 32×2×128×512 bfloat16 · q 32×2×128×576 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-ragged-bfloat16-bfloat16` | block_table 8×40 int32 · cache_seqlens 8 int32 · is_causal=True · kv_cache 1024×64×576 bfloat16 · kv_lora_rank=512 · lse 8×1×128 float32 · o 8×1×128×512 bfloat16 · q 8×1×128×576 bfloat16 | — | 未提交 | — | — | — |

### Kimi K2 · 0/1 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-fp8-bfloat16-float8_e4m3fn` | block_table 128×256 int32 · cache_seqlens 128 int32 · is_causal=True · kv_cache 32768×64×576 float8_e4m3fn · kv_lora_rank=512 · kv_scale 1 float32 · lse 128×1×64 float32 · o 128×1×64×512 bfloat16 · q 128×1×64×576 bfloat16 | — | 未提交 | — | — | — |
