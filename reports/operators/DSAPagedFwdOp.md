# DSAPagedFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/DSAPagedFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 guoyihua · 3 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py DSAPagedFwdOp --describe`


### DeepSeek-V3.2 · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-32k` | block_table 64×512 int32 · cache_seqlens 64 int32 · indices 64×1×2048 int32 · kv_cache 32768×64×656 uint8 · lse 64×1×128 float32 · o 64×1×128×512 bfloat16 · q 64×1×128×576 bfloat16 | — | 未提交 | — | — | — |
| `ds-v32-mtp-128k` | block_table 16×2048 int32 · cache_seqlens 16 int32 · indices 16×2×2048 int32 · kv_cache 32768×64×656 uint8 · lse 16×2×128 float32 · o 16×2×128×512 bfloat16 · q 16×2×128×576 bfloat16 | — | 未提交 | — | — | — |
| `ds-v32-tp2-1k` | block_table 48×22 int32 · cache_seqlens 48 int32 · indices 48×1×2048 int32 · kv_cache 1056×64×656 uint8 · lse 48×1×64 float32 · o 48×1×64×512 bfloat16 · q 48×1×64×576 bfloat16 | — | 未提交 | — | — | — |
