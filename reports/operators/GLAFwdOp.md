# GLAFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/GLAFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lihang · 12 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py GLAFwdOp --describe`


### 通用场景 · 0/12 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-b1-d64-bfloat16` | final_state 1×32×64×64 float32 · g 1×1×32×64 bfloat16 · initial_state 1×32×64×64 float32 · k 1×1×32×64 bfloat16 · o 1×1×32×64 bfloat16 · q 1×1×32×64 bfloat16 · v 1×1×32×64 bfloat16 | — | 未提交 | — | — | — |
| `decode-b8-d128-bfloat16` | final_state 8×32×128×128 float32 · g 8×1×32×128 bfloat16 · initial_state 8×32×128×128 float32 · k 8×1×32×128 bfloat16 · o 8×1×32×128 bfloat16 · q 8×1×32×128 bfloat16 · v 8×1×32×128 bfloat16 | — | 未提交 | — | — | — |
| `decode-first-token-float16` | final_state 3×24×128×128 float32 · g 3×1×24×128 float16 · k 3×1×24×128 float16 · o 3×1×24×128 float16 · q 3×1×24×128 float16 · v 3×1×24×128 float16 | — | 未提交 | — | — | — |
| `gla-continue-b4-bfloat16` | final_state 4×16×128×128 float32 · g 4×257×16×128 bfloat16 · initial_state 4×16×128×128 float32 · k 4×257×16×128 bfloat16 · o 4×257×16×128 bfloat16 · q 4×257×16×128 bfloat16 · v 4×257×16×128 bfloat16 | — | 未提交 | — | — | — |
| `gla-short-continuation-bfloat16` | final_state 1×16×128×128 float32 · g 1×257×16×128 bfloat16 · initial_state 1×16×128×128 float32 · k 1×257×16×128 bfloat16 · o 1×257×16×128 bfloat16 · q 1×257×16×128 bfloat16 · v 1×257×16×128 bfloat16 | — | 未提交 | — | — | — |
| `prefill-16k-bfloat16` | final_state 2×4×64×64 float32 · g 2×16384×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×16384×4×64 bfloat16 · o 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · v 2×16384×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-2k-bfloat16` | final_state 2×4×64×64 float32 · g 2×2048×4×64 bfloat16 · k 2×2048×4×64 bfloat16 · o 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · v 2×2048×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-3000-bfloat16` | final_state 2×4×64×64 float32 · g 2×3000×4×64 bfloat16 · k 2×3000×4×64 bfloat16 · o 2×3000×4×64 bfloat16 · q 2×3000×4×64 bfloat16 · scale=0.125 · v 2×3000×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-4k-bfloat16` | final_state 2×4×64×64 float32 · g 2×4096×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×4096×4×64 bfloat16 · o 2×4096×4×64 bfloat16 · q 2×4096×4×64 bfloat16 · v 2×4096×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-8k-bfloat16` | final_state 2×4×64×64 float32 · g 2×8192×4×64 bfloat16 · k 2×8192×4×64 bfloat16 · o 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · v 2×8192×4×64 bfloat16 | — | 未提交 | — | — | — |
| `varlen-4x1k-bfloat16` | cu_seqlens 5 int64 · cu_seqlens_cpu 5 int64 · final_state 4×4×64×64 float32 · g 1×4096×4×64 bfloat16 · k 1×4096×4×64 bfloat16 · o 1×4096×4×64 bfloat16 · q 1×4096×4×64 bfloat16 · v 1×4096×4×64 bfloat16 | — | 未提交 | — | — | — |
| `varlen-ragged-float16` | cu_seqlens 5 int64 · final_state 4×16×128×128 float32 · g 1×4096×16×128 float16 · initial_state 4×16×128×128 float32 · k 1×4096×16×128 float16 · o 1×4096×16×128 float16 · q 1×4096×16×128 float16 · v 1×4096×16×128 float16 | — | 未提交 | — | — | — |
