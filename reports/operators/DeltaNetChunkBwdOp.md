# DeltaNetChunkBwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/DeltaNetChunkBwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 guoyihua · 9 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py DeltaNetChunkBwdOp --describe`


### 通用场景 · 0/9 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deltanet-1.3b-train-bfloat16` | Au 1×16×256×64 bfloat16 · Aw 1×16×256×64 bfloat16 · S 1×16×5×128×128 float32 · beta 1×16×256 bfloat16 · chunk_size=64 · dbeta 1×16×256 bfloat16 · dk 1×16×256×128 bfloat16 · do 1×16×256×128 bfloat16 · dq 1×16×256×128 bfloat16 · dv 1×16×256×128 bfloat16 · k 1×16×256×128 bfloat16 · q 1×16×256×128 bfloat16 · u 1×16×256×128 bfloat16 · v 1×16×256×128 bfloat16 · w 1×16×256×128 bfloat16 | — | 未提交 | — | — | — |
| `train-16k-bfloat16` | Au 2×4×16384×64 bfloat16 · Aw 2×4×16384×64 bfloat16 · S 2×4×257×64×64 float32 · beta 2×4×16384 bfloat16 · chunk_size=64 · dbeta 2×4×16384 bfloat16 · dk 2×4×16384×64 bfloat16 · do 2×4×16384×64 bfloat16 · dq 2×4×16384×64 bfloat16 · dv 2×4×16384×64 bfloat16 · k 2×4×16384×64 bfloat16 · q 2×4×16384×64 bfloat16 · u 2×4×16384×64 bfloat16 · v 2×4×16384×64 bfloat16 · w 2×4×16384×64 bfloat16 | — | 未提交 | — | — | — |
| `train-16k-float16` | Au 2×4×16384×64 float16 · Aw 2×4×16384×64 float16 · S 2×4×257×64×64 float32 · beta 2×4×16384 float16 · chunk_size=64 · dbeta 2×4×16384 float16 · dk 2×4×16384×64 float16 · do 2×4×16384×64 float16 · dq 2×4×16384×64 float16 · dv 2×4×16384×64 float16 · k 2×4×16384×64 float16 · q 2×4×16384×64 float16 · u 2×4×16384×64 float16 · v 2×4×16384×64 float16 · w 2×4×16384×64 float16 | — | 未提交 | — | — | — |
| `train-2k-bfloat16` | Au 2×4×2048×64 bfloat16 · Aw 2×4×2048×64 bfloat16 · S 2×4×33×64×64 float32 · beta 2×4×2048 bfloat16 · chunk_size=64 · dbeta 2×4×2048 bfloat16 · dk 2×4×2048×64 bfloat16 · do 2×4×2048×64 bfloat16 · dq 2×4×2048×64 bfloat16 · dv 2×4×2048×64 bfloat16 · k 2×4×2048×64 bfloat16 · q 2×4×2048×64 bfloat16 · u 2×4×2048×64 bfloat16 · v 2×4×2048×64 bfloat16 · w 2×4×2048×64 bfloat16 | — | 未提交 | — | — | — |
| `train-2k-float16` | Au 2×4×2048×64 float16 · Aw 2×4×2048×64 float16 · S 2×4×33×64×64 float32 · beta 2×4×2048 float16 · chunk_size=64 · dbeta 2×4×2048 float16 · dk 2×4×2048×64 float16 · do 2×4×2048×64 float16 · dq 2×4×2048×64 float16 · dv 2×4×2048×64 float16 · k 2×4×2048×64 float16 · q 2×4×2048×64 float16 · u 2×4×2048×64 float16 · v 2×4×2048×64 float16 · w 2×4×2048×64 float16 | — | 未提交 | — | — | — |
| `train-4k-bfloat16` | Au 2×4×4096×64 bfloat16 · Aw 2×4×4096×64 bfloat16 · S 2×4×65×64×64 float32 · beta 2×4×4096 bfloat16 · chunk_size=64 · dbeta 2×4×4096 bfloat16 · dk 2×4×4096×64 bfloat16 · do 2×4×4096×64 bfloat16 · dq 2×4×4096×64 bfloat16 · dv 2×4×4096×64 bfloat16 · k 2×4×4096×64 bfloat16 · q 2×4×4096×64 bfloat16 · u 2×4×4096×64 bfloat16 · v 2×4×4096×64 bfloat16 · w 2×4×4096×64 bfloat16 | — | 未提交 | — | — | — |
| `train-4k-float16` | Au 2×4×4096×64 float16 · Aw 2×4×4096×64 float16 · S 2×4×65×64×64 float32 · beta 2×4×4096 float16 · chunk_size=64 · dbeta 2×4×4096 float16 · dk 2×4×4096×64 float16 · do 2×4×4096×64 float16 · dq 2×4×4096×64 float16 · dv 2×4×4096×64 float16 · k 2×4×4096×64 float16 · q 2×4×4096×64 float16 · u 2×4×4096×64 float16 · v 2×4×4096×64 float16 · w 2×4×4096×64 float16 | — | 未提交 | — | — | — |
| `train-8k-bfloat16` | Au 2×4×8192×64 bfloat16 · Aw 2×4×8192×64 bfloat16 · S 2×4×129×64×64 float32 · beta 2×4×8192 bfloat16 · chunk_size=64 · dbeta 2×4×8192 bfloat16 · dk 2×4×8192×64 bfloat16 · do 2×4×8192×64 bfloat16 · dq 2×4×8192×64 bfloat16 · dv 2×4×8192×64 bfloat16 · k 2×4×8192×64 bfloat16 · q 2×4×8192×64 bfloat16 · u 2×4×8192×64 bfloat16 · v 2×4×8192×64 bfloat16 · w 2×4×8192×64 bfloat16 | — | 未提交 | — | — | — |
| `train-8k-float16` | Au 2×4×8192×64 float16 · Aw 2×4×8192×64 float16 · S 2×4×129×64×64 float32 · beta 2×4×8192 float16 · chunk_size=64 · dbeta 2×4×8192 float16 · dk 2×4×8192×64 float16 · do 2×4×8192×64 float16 · dq 2×4×8192×64 float16 · dv 2×4×8192×64 float16 · k 2×4×8192×64 float16 · q 2×4×8192×64 float16 · u 2×4×8192×64 float16 · v 2×4×8192×64 float16 · w 2×4×8192×64 float16 | — | 未提交 | — | — | — |
