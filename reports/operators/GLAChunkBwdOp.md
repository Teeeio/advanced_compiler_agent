# GLAChunkBwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/GLAChunkBwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 wangyikang · 8 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py GLAChunkBwdOp --describe`


### 通用场景 · 0/8 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-16k-bfloat16` | chunk_size=64 · dg 2×16384×4×64 float32 · dht 2×4×64×64 float32 · dk 2×16384×4×64 float32 · do 2×16384×4×64 bfloat16 · dq 2×16384×4×64 float32 · dv 2×16384×4×64 float32 · g 2×16384×4×64 bfloat16 · h 2×257×4×64×64 float32 · has_initial_state=False · k 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · scale=0.125 · v 2×16384×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-16k-float16` | chunk_size=64 · dg 2×16384×4×64 float32 · dht 2×4×64×64 float32 · dk 2×16384×4×64 float32 · do 2×16384×4×64 float16 · dq 2×16384×4×64 float32 · dv 2×16384×4×64 float32 · g 2×16384×4×64 float16 · h 2×257×4×64×64 float32 · has_initial_state=False · k 2×16384×4×64 float16 · q 2×16384×4×64 float16 · scale=0.125 · v 2×16384×4×64 float16 | — | 未提交 | — | — | — |
| `train-2k-bfloat16` | chunk_size=64 · dg 2×2048×4×64 float32 · dht 2×4×64×64 float32 · dk 2×2048×4×64 float32 · do 2×2048×4×64 bfloat16 · dq 2×2048×4×64 float32 · dv 2×2048×4×64 float32 · g 2×2048×4×64 bfloat16 · h 2×33×4×64×64 float32 · has_initial_state=False · k 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · scale=0.125 · v 2×2048×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-2k-float16` | chunk_size=64 · dg 2×2048×4×64 float32 · dht 2×4×64×64 float32 · dk 2×2048×4×64 float32 · do 2×2048×4×64 float16 · dq 2×2048×4×64 float32 · dv 2×2048×4×64 float32 · g 2×2048×4×64 float16 · h 2×33×4×64×64 float32 · has_initial_state=False · k 2×2048×4×64 float16 · q 2×2048×4×64 float16 · scale=0.125 · v 2×2048×4×64 float16 | — | 未提交 | — | — | — |
| `train-4k-bfloat16` | chunk_size=64 · dg 2×4096×4×64 float32 · dht 2×4×64×64 float32 · dk 2×4096×4×64 float32 · do 2×4096×4×64 bfloat16 · dq 2×4096×4×64 float32 · dv 2×4096×4×64 float32 · g 2×4096×4×64 bfloat16 · h 2×65×4×64×64 float32 · has_initial_state=False · k 2×4096×4×64 bfloat16 · q 2×4096×4×64 bfloat16 · scale=0.125 · v 2×4096×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-4k-float16` | chunk_size=64 · dg 2×4096×4×64 float32 · dht 2×4×64×64 float32 · dk 2×4096×4×64 float32 · do 2×4096×4×64 float16 · dq 2×4096×4×64 float32 · dv 2×4096×4×64 float32 · g 2×4096×4×64 float16 · h 2×65×4×64×64 float32 · has_initial_state=False · k 2×4096×4×64 float16 · q 2×4096×4×64 float16 · scale=0.125 · v 2×4096×4×64 float16 | — | 未提交 | — | — | — |
| `train-8k-bfloat16` | chunk_size=64 · dg 2×8192×4×64 float32 · dht 2×4×64×64 float32 · dk 2×8192×4×64 float32 · do 2×8192×4×64 bfloat16 · dq 2×8192×4×64 float32 · dv 2×8192×4×64 float32 · g 2×8192×4×64 bfloat16 · h 2×129×4×64×64 float32 · has_initial_state=False · k 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · scale=0.125 · v 2×8192×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-8k-float16` | chunk_size=64 · dg 2×8192×4×64 float32 · dht 2×4×64×64 float32 · dk 2×8192×4×64 float32 · do 2×8192×4×64 float16 · dq 2×8192×4×64 float32 · dv 2×8192×4×64 float32 · g 2×8192×4×64 float16 · h 2×129×4×64×64 float32 · has_initial_state=False · k 2×8192×4×64 float16 · q 2×8192×4×64 float16 · scale=0.125 · v 2×8192×4×64 float16 | — | 未提交 | — | — | — |
