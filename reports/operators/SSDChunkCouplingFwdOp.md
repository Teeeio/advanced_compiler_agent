# SSDChunkCouplingFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/SSDChunkCouplingFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lvpanhao · 3 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py SSDChunkCouplingFwdOp --describe`


### 通用场景 · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-2p7b-bfloat16` | B_mat 4×2048×1×128 bfloat16 · C_mat 4×2048×1×128 bfloat16 · cb 4×8×1×256×256 bfloat16 · chunk_len=256 | — | 未提交 | — | — | — |
| `mamba2-780m-float16` | B_mat 1×4096×1×128 float16 · C_mat 1×4096×1×128 float16 · cb 1×16×1×256×256 float16 · chunk_len=256 | — | 未提交 | — | — | — |
| `mamba2-grouped-prefill-float16` | B_mat 3×3072×8×128 float16 · C_mat 3×3072×8×128 float16 · cb 3×12×8×256×256 float16 · chunk_len=256 | — | 未提交 | — | — | — |
