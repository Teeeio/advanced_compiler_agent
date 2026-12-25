# DeltaNetRecurrentFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/DeltaNetRecurrentFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 wangyikang · 8 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py DeltaNetRecurrentFwdOp --describe`


### 通用场景 · 0/8 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `serving-b1-h16-bfloat16` | beta 1×16 bfloat16 · k 1×16×128 bfloat16 · new_state 1×16×128×128 bfloat16 · o 1×16×128 bfloat16 · q 1×16×128 bfloat16 · state 1×16×128×128 bfloat16 · v 1×16×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b1-h32-bfloat16` | beta 1×32 bfloat16 · k 1×32×128 bfloat16 · new_state 1×32×128×128 bfloat16 · o 1×32×128 bfloat16 · q 1×32×128 bfloat16 · state 1×32×128×128 bfloat16 · v 1×32×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b1-h48-bfloat16` | beta 1×48 bfloat16 · k 1×48×128 bfloat16 · new_state 1×48×128×128 bfloat16 · o 1×48×128 bfloat16 · q 1×48×128 bfloat16 · state 1×48×128×128 bfloat16 · v 1×48×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b1-h64-bfloat16` | beta 1×64 bfloat16 · k 1×64×128 bfloat16 · new_state 1×64×128×128 bfloat16 · o 1×64×128 bfloat16 · q 1×64×128 bfloat16 · state 1×64×128×128 bfloat16 · v 1×64×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b1-h8-bfloat16` | beta 1×8 bfloat16 · k 1×8×128 bfloat16 · new_state 1×8×128×128 bfloat16 · o 1×8×128 bfloat16 · q 1×8×128 bfloat16 · state 1×8×128×128 bfloat16 · v 1×8×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b8-h32-bfloat16` | beta 8×32 bfloat16 · k 8×32×128 bfloat16 · new_state 8×32×128×128 bfloat16 · o 8×32×128 bfloat16 · q 8×32×128 bfloat16 · state 8×32×128×128 bfloat16 · v 8×32×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b8-h48-bfloat16` | beta 8×48 bfloat16 · k 8×48×128 bfloat16 · new_state 8×48×128×128 bfloat16 · o 8×48×128 bfloat16 · q 8×48×128 bfloat16 · state 8×48×128×128 bfloat16 · v 8×48×128 bfloat16 | — | 未提交 | — | — | — |
| `serving-b8-h64-bfloat16` | beta 8×64 bfloat16 · k 8×64×128 bfloat16 · new_state 8×64×128×128 bfloat16 · o 8×64×128 bfloat16 · q 8×64×128 bfloat16 · state 8×64×128×128 bfloat16 · v 8×64×128 bfloat16 | — | 未提交 | — | — | — |
