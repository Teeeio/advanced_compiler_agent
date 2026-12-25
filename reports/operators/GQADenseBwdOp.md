# GQADenseBwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/GQADenseBwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 liqianrui · 16 例 · 平均 MFU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py GQADenseBwdOp --describe`


### 通用场景 · 0/8 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-long-bfloat16` | dk 1×2048×8×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×8×128 bfloat16 · is_causal=True · k 1×2048×8×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-long-float16` | dk 1×2048×8×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×8×128 float16 · is_causal=True · k 1×2048×8×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-long-mha-bfloat16` | dk 1×2048×64×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×64×128 bfloat16 · is_causal=True · k 1×2048×64×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×64×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-long-mha-float16` | dk 1×2048×64×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×64×128 float16 · is_causal=True · k 1×2048×64×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×64×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-short-bfloat16` | dk 2×512×8×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×8×128 bfloat16 · is_causal=True · k 2×512×8×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-short-float16` | dk 2×512×8×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×8×128 float16 · is_causal=True · k 2×512×8×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-short-mha-bfloat16` | dk 2×512×64×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×64×128 bfloat16 · is_causal=True · k 2×512×64×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×64×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-70b-short-mha-float16` | dk 2×512×64×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×64×128 float16 · is_causal=True · k 2×512×64×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×64×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |

### Llama 8B · 0/8 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-long-bfloat16` | dk 2×2048×8×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×8×128 bfloat16 · is_causal=True · k 2×2048×8×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-float16` | dk 2×2048×8×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×8×128 float16 · is_causal=True · k 2×2048×8×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-mha-bfloat16` | dk 2×2048×32×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×32×128 bfloat16 · is_causal=True · k 2×2048×32×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-mha-float16` | dk 2×2048×32×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×32×128 float16 · is_causal=True · k 2×2048×32×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×32×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-bfloat16` | dk 4×512×8×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×8×128 bfloat16 · is_causal=True · k 4×512×8×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-float16` | dk 4×512×8×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×8×128 float16 · is_causal=True · k 4×512×8×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-mha-bfloat16` | dk 4×512×32×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×32×128 bfloat16 · is_causal=True · k 4×512×32×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-mha-float16` | dk 4×512×32×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×32×128 float16 · is_causal=True · k 4×512×32×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×32×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
