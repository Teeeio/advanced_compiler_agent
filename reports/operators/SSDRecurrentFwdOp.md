# SSDRecurrentFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/SSDRecurrentFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lihang · 4 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py SSDRecurrentFwdOp --describe`


### 通用场景 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-bfloat16` | A 64×64×128 float32 · B_in 1×1×128 bfloat16 · C_in 1×1×128 bfloat16 · dt 1×64×64 float32 · state 1×64×64×128 float32 · x 1×64×64 bfloat16 · y_out 1×64×64 float32 | — | 未提交 | — | — | — |
| `mamba2-1p3b-float16` | A 64×64×128 float32 · B_in 1×1×128 float16 · C_in 1×1×128 float16 · dt 1×64×64 float32 · state 1×64×64×128 float32 · x 1×64×64 float16 · y_out 1×64×64 float32 | — | 未提交 | — | — | — |
| `mamba2-2p7b-float16` | A 80×64×128 float32 · B_in 8×1×128 float16 · C_in 8×1×128 float16 · dt 8×80×64 float32 · state 8×80×64×128 float32 · x 8×80×64 float16 · y_out 8×80×64 float32 | — | 未提交 | — | — | — |
| `mamba2-780m-float16` | A 48×64×128 float32 · B_in 32×1×128 float16 · C_in 32×1×128 float16 · dt 32×48×64 float32 · state 32×48×64×128 float32 · x 32×48×64 float16 · y_out 32×48×64 float32 | — | 未提交 | — | — | — |
