# Mamba2FwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/Mamba2FwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 fanfangfei · 8 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py Mamba2FwdOp --describe`


### 通用场景 · 0/8 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-dt-bias-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_bias 64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | — | 未提交 | — | — | — |
| `mamba2-1p3b-dt-bias-init-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_bias 64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · initial_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | — | 未提交 | — | — | — |
| `mamba2-1p3b-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | — | 未提交 | — | — | — |
| `mamba2-1p3b-init-float16` | A 64 float32 · B 1×8192×1×128 float16 · C 1×8192×1×128 float16 · chunk_size=256 · dt 1×8192×64 float32 · dt_softplus=True · final_states 1×64×64×128 float32 · initial_states 1×64×64×128 float32 · x 1×8192×64×64 float16 · y 1×8192×64×64 float32 | — | 未提交 | — | — | — |
| `mamba2-2p7b-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | — | 未提交 | — | — | — |
| `mamba2-2p7b-dt-bias-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_bias 80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | — | 未提交 | — | — | — |
| `mamba2-2p7b-dt-bias-init-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_bias 80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · initial_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | — | 未提交 | — | — | — |
| `mamba2-2p7b-init-bfloat16` | A 80 float32 · B 1×2048×1×128 bfloat16 · C 1×2048×1×128 bfloat16 · chunk_size=256 · dt 1×2048×80 float32 · dt_softplus=True · final_states 1×80×64×128 float32 · initial_states 1×80×64×128 float32 · x 1×2048×80×64 bfloat16 · y 1×2048×80×64 float32 | — | 未提交 | — | — | — |
