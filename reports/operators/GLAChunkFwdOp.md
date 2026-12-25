# GLAChunkFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/GLAChunkFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 duanyingjun · 8 例 · 平均 MFU ≥ 80%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py GLAChunkFwdOp --describe`


### 通用场景 · 0/8 已测 · MFU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-16k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×16384×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×16384×4×64 bfloat16 · o 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · scale=0.125 · v 2×16384×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-16k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×16384×4×64 float16 · initial_state 2×4×64×64 float32 · k 2×16384×4×64 float16 · o 2×16384×4×64 float16 · q 2×16384×4×64 float16 · scale=0.125 · v 2×16384×4×64 float16 | — | 未提交 | — | — | — |
| `train-2k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×2048×4×64 bfloat16 · k 2×2048×4×64 bfloat16 · o 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · scale=0.125 · v 2×2048×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-2k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×2048×4×64 float16 · k 2×2048×4×64 float16 · o 2×2048×4×64 float16 · q 2×2048×4×64 float16 · scale=0.125 · v 2×2048×4×64 float16 | — | 未提交 | — | — | — |
| `train-4k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×4096×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×4096×4×64 bfloat16 · o 2×4096×4×64 bfloat16 · q 2×4096×4×64 bfloat16 · scale=0.125 · v 2×4096×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-4k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×4096×4×64 float16 · initial_state 2×4×64×64 float32 · k 2×4096×4×64 float16 · o 2×4096×4×64 float16 · q 2×4096×4×64 float16 · scale=0.125 · v 2×4096×4×64 float16 | — | 未提交 | — | — | — |
| `train-8k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×8192×4×64 bfloat16 · k 2×8192×4×64 bfloat16 · o 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · scale=0.125 · v 2×8192×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-8k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×8192×4×64 float16 · k 2×8192×4×64 float16 · o 2×8192×4×64 float16 · q 2×8192×4×64 float16 · scale=0.125 · v 2×8192×4×64 float16 | — | 未提交 | — | — | — |
