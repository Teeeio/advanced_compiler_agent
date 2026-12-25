# MLADenseBwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MLADenseBwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lvpanhao · 5 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MLADenseBwdOp --describe`


### 通用场景 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v2-lite-3k-bfloat16` | dk 4×3072×16×192 bfloat16 · do 4×3072×16×128 bfloat16 · dq 4×3072×16×192 bfloat16 · dv 4×3072×16×128 bfloat16 · is_causal=True · k 4×3072×16×192 bfloat16 · lse 4×16×3072 float32 · o 4×3072×16×128 bfloat16 · q 4×3072×16×192 bfloat16 · v 4×3072×16×128 bfloat16 | — | 未提交 | — | — | — |

### DeepSeek-V3 · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-4k-bfloat16` | dk 1×4096×128×192 bfloat16 · do 1×4096×128×128 bfloat16 · dq 1×4096×128×192 bfloat16 · dv 1×4096×128×128 bfloat16 · is_causal=True · k 1×4096×128×192 bfloat16 · lse 1×128×4096 float32 · o 1×4096×128×128 bfloat16 · q 1×4096×128×192 bfloat16 · v 1×4096×128×128 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-4k-float16` | dk 1×4096×128×192 float16 · do 1×4096×128×128 float16 · dq 1×4096×128×192 float16 · dv 1×4096×128×128 float16 · is_causal=True · k 1×4096×128×192 float16 · lse 1×128×4096 float32 · o 1×4096×128×128 float16 · q 1×4096×128×192 float16 · v 1×4096×128×128 float16 | — | 未提交 | — | — | — |
| `ds-v3-b2-8k-bfloat16` | dk 2×8192×128×192 bfloat16 · do 2×8192×128×128 bfloat16 · dq 2×8192×128×192 bfloat16 · dv 2×8192×128×128 bfloat16 · is_causal=True · k 2×8192×128×192 bfloat16 · lse 2×128×8192 float32 · o 2×8192×128×128 bfloat16 · q 2×8192×128×192 bfloat16 · v 2×8192×128×128 bfloat16 | — | 未提交 | — | — | — |

### Kimi K2 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-8k-bfloat16` | dk 1×8192×64×192 bfloat16 · do 1×8192×64×128 bfloat16 · dq 1×8192×64×192 bfloat16 · dv 1×8192×64×128 bfloat16 · is_causal=True · k 1×8192×64×192 bfloat16 · lse 1×64×8192 float32 · o 1×8192×64×128 bfloat16 · q 1×8192×64×192 bfloat16 · v 1×8192×64×128 bfloat16 | — | 未提交 | — | — | — |
