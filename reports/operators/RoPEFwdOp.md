# RoPEFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/RoPEFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lvpanhao · 7 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py RoPEFwdOp --describe`


### 通用场景 · 0/7 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `interleaved-1d-2k-float16` | base=10000.0 · input_layout=1d · output 2048×64 float16 · rope_layout=interleaved · x 2048×64 float16 | — | 未提交 | — | — | — |
| `interleaved-1d-5k-float32` | base=10000.0 · input_layout=1d · output 5120×128 float32 · rope_layout=interleaved · x 5120×128 float32 | — | 未提交 | — | — | — |
| `interleaved-2d-2k-bfloat16` | base=10000.0 · input_layout=2d · output 2×2048×32×128 bfloat16 · rope_layout=interleaved · x 2×2048×32×128 bfloat16 | — | 未提交 | — | — | — |
| `neox-1d-2k-float16` | base=10000.0 · input_layout=1d · output 2048×64 float16 · rope_layout=neox · x 2048×64 float16 | — | 未提交 | — | — | — |
| `neox-1d-2k-float32` | base=10000.0 · input_layout=1d · output 2048×64 float32 · rope_layout=neox · x 2048×64 float32 | — | 未提交 | — | — | — |
| `neox-1d-4k-bfloat16` | base=10000.0 · input_layout=1d · output 4096×128 bfloat16 · rope_layout=neox · x 4096×128 bfloat16 | — | 未提交 | — | — | — |
| `neox-2d-2k-float16` | base=10000.0 · input_layout=2d · output 2×2048×32×128 float16 · rope_layout=neox · x 2×2048×32×128 float16 | — | 未提交 | — | — | — |
