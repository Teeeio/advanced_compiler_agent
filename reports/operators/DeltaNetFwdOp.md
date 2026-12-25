# DeltaNetFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/DeltaNetFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lihang · 18 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py DeltaNetFwdOp --describe`


### 通用场景 · 0/18 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-continued-bfloat16` | beta 8×1×32 bfloat16 · final_state 8×32×128×128 float32 · initial_state 8×32×128×128 float32 · k 8×1×32×128 bfloat16 · o 8×1×32×128 bfloat16 · q 8×1×32×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 8×1×32×128 bfloat16 | — | 未提交 | — | — | — |
| `decode-continued-float16` | beta 8×1×32 float16 · final_state 8×32×128×128 float32 · initial_state 8×32×128×128 float32 · k 8×1×32×128 float16 · o 8×1×32×128 float16 · q 8×1×32×128 float16 · use_qk_l2norm_in_kernel=False · v 8×1×32×128 float16 | — | 未提交 | — | — | — |
| `decode-fresh-bfloat16` | beta 8×1×32 bfloat16 · final_state 8×32×128×128 float32 · k 8×1×32×128 bfloat16 · o 8×1×32×128 bfloat16 · q 8×1×32×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 8×1×32×128 bfloat16 | — | 未提交 | — | — | — |
| `decode-l2norm-bfloat16` | beta 4×1×16 bfloat16 · final_state 4×16×128×128 float32 · initial_state 4×16×128×128 float32 · k 4×1×16×128 bfloat16 · o 4×1×16×128 bfloat16 · q 4×1×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 4×1×16×128 bfloat16 | — | 未提交 | — | — | — |
| `decode-narrow-b17-bfloat16` | beta 17×1×6 bfloat16 · final_state 17×6×64×64 float32 · initial_state 17×6×64×64 float32 · k 17×1×6×64 bfloat16 · o 17×1×6×64 bfloat16 · q 17×1×6×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 17×1×6×64 bfloat16 | — | 未提交 | — | — | — |
| `deltanet-1.3b-cont-b4-bfloat16` | beta 4×257×16 bfloat16 · final_state 4×16×128×128 float32 · initial_state 4×16×128×128 float32 · k 4×257×16×128 bfloat16 · o 4×257×16×128 bfloat16 · q 4×257×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 4×257×16×128 bfloat16 | — | 未提交 | — | — | — |
| `deltanet-1.3b-continue-bfloat16` | beta 1×257×16 bfloat16 · final_state 1×16×128×128 float32 · initial_state 1×16×128×128 float32 · k 1×257×16×128 bfloat16 · o 1×257×16×128 bfloat16 · q 1×257×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 1×257×16×128 bfloat16 | — | 未提交 | — | — | — |
| `deltanet-1.3b-decode-b32-bfloat16` | beta 32×1×16 bfloat16 · final_state 32×16×128×128 float32 · initial_state 32×16×128×128 float32 · k 32×1×16×128 bfloat16 · o 32×1×16×128 bfloat16 · q 32×1×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 32×1×16×128 bfloat16 | — | 未提交 | — | — | — |
| `prefill-12k-continued-bfloat16` | beta 2×12288×4 bfloat16 · final_state 2×4×64×64 float32 · initial_state 2×4×64×64 float32 · k 2×12288×4×64 bfloat16 · o 2×12288×4×64 bfloat16 · q 2×12288×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×12288×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-16k-bfloat16` | beta 2×16384×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×16384×4×64 bfloat16 · o 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×16384×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-2k-bfloat16` | beta 2×2048×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×2048×4×64 bfloat16 · o 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×2048×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-3000-bfloat16` | beta 2×3000×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×3000×4×64 bfloat16 · o 2×3000×4×64 bfloat16 · q 2×3000×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×3000×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-4k-bfloat16` | beta 1×4096×16 bfloat16 · final_state 1×16×128×128 float32 · k 1×4096×16×128 bfloat16 · o 1×4096×16×128 bfloat16 · q 1×4096×16×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 1×4096×16×128 bfloat16 | — | 未提交 | — | — | — |
| `prefill-8k-bfloat16` | beta 2×8192×4 bfloat16 · final_state 2×4×64×64 float32 · k 2×8192×4×64 bfloat16 · o 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 2×8192×4×64 bfloat16 | — | 未提交 | — | — | — |
| `prefill-l2norm-4k-bfloat16` | beta 1×4096×16 bfloat16 · final_state 1×16×128×128 float32 · k 1×4096×16×128 bfloat16 · o 1×4096×16×128 bfloat16 · q 1×4096×16×128 bfloat16 · use_qk_l2norm_in_kernel=True · v 1×4096×16×128 bfloat16 | — | 未提交 | — | — | — |
| `prefill-l2norm-ragged-bfloat16` | beta 1×3000×6 bfloat16 · cu_seqlens 5 int64 · cu_seqlens_cpu 5 int64 · final_state 4×6×64×64 float32 · k 1×3000×6×64 bfloat16 · o 1×3000×6×64 bfloat16 · q 1×3000×6×64 bfloat16 · use_qk_l2norm_in_kernel=True · v 1×3000×6×64 bfloat16 | — | 未提交 | — | — | — |
| `varlen-4x1k-bfloat16` | beta 1×4096×4 bfloat16 · cu_seqlens 5 int64 · cu_seqlens_cpu 5 int64 · final_state 4×4×64×64 float32 · k 1×4096×4×64 bfloat16 · o 1×4096×4×64 bfloat16 · q 1×4096×4×64 bfloat16 · use_qk_l2norm_in_kernel=False · v 1×4096×4×64 bfloat16 | — | 未提交 | — | — | — |
| `varlen-ragged-bfloat16` | beta 1×4096×16 bfloat16 · cu_seqlens 5 int64 · final_state 4×16×128×128 float32 · initial_state 4×16×128×128 float32 · k 1×4096×16×128 bfloat16 · o 1×4096×16×128 bfloat16 · q 1×4096×16×128 bfloat16 · use_qk_l2norm_in_kernel=False · v 1×4096×16×128 bfloat16 | — | 未提交 | — | — | — |
