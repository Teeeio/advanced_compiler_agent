# SelectiveScanFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/SelectiveScanFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 fanfangfei · 9 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py SelectiveScanFwdOp --describe`


### 通用场景 · 0/9 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `bare-scan-bfloat16` | A 2048×16 float32 · B_in 4×1×16×1024 bfloat16 · C_in 4×1×16×1024 bfloat16 · delta 4×2048×1024 bfloat16 · delta_softplus=True · final_states 4×2048×16 float32 · u 4×2048×1024 bfloat16 · y 4×2048×1024 bfloat16 · z 4×2048×1024 bfloat16 | — | 未提交 | — | — | — |
| `grouped-state-bfloat16` | A 4096×32 float32 · B_in 8×8×32×2048 bfloat16 · C_in 8×8×32×2048 bfloat16 · D_in 4096 float32 · delta 8×4096×2048 bfloat16 · delta_bias 4096 float32 · delta_softplus=True · final_states 8×4096×32 float32 · u 8×4096×2048 bfloat16 · y 8×4096×2048 bfloat16 · z 8×4096×2048 bfloat16 | — | 未提交 | — | — | — |
| `mamba-1.4b-prefill-bfloat16` | A 4096×16 float32 · B_in 1×1×16×4096 bfloat16 · C_in 1×1×16×4096 bfloat16 · D_in 4096 float32 · delta 1×4096×4096 bfloat16 · delta_bias 4096 float32 · delta_softplus=True · final_states 1×4096×16 float32 · u 1×4096×4096 bfloat16 · y 1×4096×4096 bfloat16 · z 1×4096×4096 bfloat16 | — | 未提交 | — | — | — |
| `mamba-130m-no-gate-float32` | A 1536×16 float32 · B_in 1×1×16×4096 float32 · C_in 1×1×16×4096 float32 · D_in 1536 float32 · delta 1×1536×4096 float32 · delta_bias 1536 float32 · delta_softplus=True · final_states 1×1536×16 float32 · u 1×1536×4096 float32 · y 1×1536×4096 float32 | — | 未提交 | — | — | — |
| `mamba-2.8b-decode-b64-bfloat16` | A 5120×16 float32 · B_in 64×1×16×1 bfloat16 · C_in 64×1×16×1 bfloat16 · D_in 5120 float32 · delta 64×5120×1 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 64×5120×16 float32 · initial_states 64×5120×16 float32 · u 64×5120×1 bfloat16 · y 64×5120×1 bfloat16 · z 64×5120×1 bfloat16 | — | 未提交 | — | — | — |
| `mamba-2.8b-decode-bfloat16` | A 5120×16 float32 · B_in 1×1×16×1 bfloat16 · C_in 1×1×16×1 bfloat16 · D_in 5120 float32 · delta 1×5120×1 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · initial_states 1×5120×16 float32 · u 1×5120×1 bfloat16 · y 1×5120×1 bfloat16 · z 1×5120×1 bfloat16 | — | 未提交 | — | — | — |
| `mamba-2.8b-packed-bfloat16` | A 5120×16 float32 · B_in 1×1×16×4096 bfloat16 · C_in 1×1×16×4096 bfloat16 · D_in 5120 float32 · delta 1×5120×4096 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · seq_idx 1×4096 int32 · u 1×5120×4096 bfloat16 · y 1×5120×4096 bfloat16 · z 1×5120×4096 bfloat16 | — | 未提交 | — | — | — |
| `mamba-2.8b-prefill-bfloat16` | A 5120×16 float32 · B_in 1×1×16×4096 bfloat16 · C_in 1×1×16×4096 bfloat16 · D_in 5120 float32 · delta 1×5120×4096 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · u 1×5120×4096 bfloat16 · y 1×5120×4096 bfloat16 · z 1×5120×4096 bfloat16 | — | 未提交 | — | — | — |
| `mamba-2.8b-prefill-float16` | A 5120×16 float32 · B_in 1×1×16×4096 float16 · C_in 1×1×16×4096 float16 · D_in 5120 float32 · delta 1×5120×4096 float16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · u 1×5120×4096 float16 · y 1×5120×4096 float16 · z 1×5120×4096 float16 | — | 未提交 | — | — | — |
