# SSDStatePassingFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/SSDStatePassingFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 guoyihua · 6 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py SSDStatePassingFwdOp --describe`


### 通用场景 · 0/6 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-bfloat16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-1p3b-flat-float32` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×8192 float32 · initial_states 1×64×8192 float32 · prev_states 1×16×64×8192 float32 · states 1×16×64×8192 float32 | — | 未提交 | — | — | — |
| `mamba2-1p3b-float16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 float16 | — | 未提交 | — | — | — |
| `mamba2-1p3b-init-bfloat16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · initial_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-1p3b-init-float16` | dA_chunk_cumsum 1×64×16 float32 · final_states 1×64×128 float32 · initial_states 1×64×128 float32 · prev_states 1×16×64×128 float32 · states 1×16×64×128 float16 | — | 未提交 | — | — | — |
| `mamba2-2p7b-float16` | dA_chunk_cumsum 2×80×128 float32 · final_states 2×80×128 float32 · prev_states 2×128×80×128 float32 · states 2×128×80×128 float16 | — | 未提交 | — | — | — |
