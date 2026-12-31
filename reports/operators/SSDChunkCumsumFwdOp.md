# SSDChunkCumsumFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/SSDChunkCumsumFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 liqianrui · 5 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py SSDChunkCumsumFwdOp --describe`

**当前用例版本**　`ssd-cumsum-event-03`


### 通用场景 · 共 5 例 · 暂无性能实测

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-780m-float16` | dt 1×4096×48 float32 · A 48 float32 · dt_out 1×48×16×256 float16 · dA_cumsum 1×48×16×256 float32 · chunk_len=256 · out_dtype=float16 · dt_softplus=True · dt_min=0.0 · dt_max=Infinity | — | 未提交 | — | — | — |
| `mamba2-1p3b-bfloat16` | dt 8×2048×64 float32 · A 64 float32 · dt_out 8×64×8×256 bfloat16 · dA_cumsum 8×64×8×256 float32 · chunk_len=256 · out_dtype=bfloat16 · dt_softplus=True · dt_min=0.0 · dt_max=Infinity | — | 未提交 | — | — | — |
| `mamba2-780m-dt-bias-float16` | dt 1×4096×48 float32 · A 48 float32 · dt_bias 48 float32 · dt_out 1×48×16×256 float16 · dA_cumsum 1×48×16×256 float32 · chunk_len=256 · out_dtype=float16 · dt_softplus=True · dt_min=0.0 · dt_max=Infinity | — | 未提交 | — | — | — |
| `mamba2-1p3b-dt-bias-bfloat16` | dt 8×2048×64 float32 · A 64 float32 · dt_bias 64 float32 · dt_out 8×64×8×256 bfloat16 · dA_cumsum 8×64×8×256 float32 · chunk_len=256 · out_dtype=bfloat16 · dt_softplus=True · dt_min=0.0 · dt_max=Infinity | — | 未提交 | — | — | — |
| `mamba2-2p7b-float16` | dt 2×32768×80 float32 · A 80 float32 · dt_bias 80 float32 · dt_out 2×80×128×256 float16 · dA_cumsum 2×80×128×256 float32 · chunk_len=256 · out_dtype=float16 · dt_softplus=True · dt_min=0.0 · dt_max=Infinity | — | 未提交 | — | — | — |
