# MHADecodePagedWithKVCacheFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MHADecodePagedWithKVCacheFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 guoyihua · 7 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MHADecodePagedWithKVCacheFwdOp --describe`


### 通用场景 · 0/7 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `opt-1.3b-b1-float16` | block_table 1×16 int32 · is_causal=False · k 2048×32×64 float16 · o 1×1×32×64 float16 · page_size=128 · q 1×1×32×64 float16 · real_seqlen_kv 1 int32 · v 2048×32×64 float16 | — | 未提交 | — | — | — |
| `opt-1.3b-b16-float16` | block_table 16×16 int32 · is_causal=False · k 32768×32×64 float16 · o 16×1×32×64 float16 · page_size=128 · q 16×1×32×64 float16 · real_seqlen_kv 16 int32 · v 32768×32×64 float16 | — | 未提交 | — | — | — |
| `serving-b2-float16` | block_table 2×4 int32 · is_causal=False · k 1024×8×64 float16 · o 2×1×8×64 float16 · page_size=256 · q 2×1×8×64 float16 · real_seqlen_kv 2 int32 · v 1024×8×64 float16 | — | 未提交 | — | — | — |
| `serving-kv1k-float16` | block_table 1×4 int32 · is_causal=False · k 1024×8×64 float16 · o 1×1×8×64 float16 · page_size=256 · q 1×1×8×64 float16 · real_seqlen_kv 1 int32 · v 1024×8×64 float16 | — | 未提交 | — | — | — |
| `serving-kv512-float16` | block_table 1×2 int32 · is_causal=False · k 512×8×64 float16 · o 1×1×8×64 float16 · page_size=256 · q 1×1×8×64 float16 · real_seqlen_kv 1 int32 · v 512×8×64 float16 | — | 未提交 | — | — | — |
| `serving-p128-float16` | block_table 1×4 int32 · is_causal=False · k 512×16×128 float16 · o 1×1×16×128 float16 · page_size=128 · q 1×1×16×128 float16 · real_seqlen_kv 1 int32 · v 512×16×128 float16 | — | 未提交 | — | — | — |
| `speculative-decode-float16` | block_table 2×4 int32 · is_causal=True · k 1024×8×64 float16 · o 2×4×8×64 float16 · page_size=256 · q 2×4×8×64 float16 · real_seqlen_kv 2 int32 · v 1024×8×64 float16 | — | 未提交 | — | — | — |
