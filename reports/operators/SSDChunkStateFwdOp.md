# SSDChunkStateFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/SSDChunkStateFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 liqianrui · 6 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py SSDChunkStateFwdOp --describe`


### 通用场景 · 0/6 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-1p3b-float16-float32` | Bmat 2×32768×1×128 float16 · dA_cumsum 2×64×128×256 float32 · dt 2×64×128×256 float32 · seq_idx 2×32768 int32 · states 2×128×64×64×128 float32 · x 2×32768×64×64 float16 | — | 未提交 | — | — | — |
| `mamba2-2p7b-bfloat16-float32` | Bmat 4×2048×1×128 bfloat16 · dA_cumsum 4×80×8×256 float32 · dt 4×80×8×256 float32 · states 4×8×80×64×128 float32 · x 4×2048×80×64 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-780m-bfloat16-float32` | Bmat 1×4096×1×128 bfloat16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 float32 · states 1×16×48×64×128 float32 · x 1×4096×48×64 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-780m-float16-float32` | Bmat 1×4096×1×128 float16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 float32 · states 1×16×48×64×128 float32 · x 1×4096×48×64 float16 | — | 未提交 | — | — | — |
| `mamba2-780m-seq-idx-bfloat16-float32` | Bmat 1×4096×1×128 bfloat16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 float32 · seq_idx 1×4096 int32 · states 1×16×48×64×128 float32 · x 1×4096×48×64 bfloat16 | — | 未提交 | — | — | — |
| `mamba2-780m-seq-idx-float16-float32` | Bmat 1×4096×1×128 float16 · dA_cumsum 1×48×16×256 float32 · dt 1×48×16×256 float32 · seq_idx 1×4096 int32 · states 1×16×48×64×128 float32 · x 1×4096×48×64 float16 | — | 未提交 | — | — | — |
