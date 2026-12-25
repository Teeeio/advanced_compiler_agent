# EngramGateConvBwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/EngramGateConvBwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lvpanhao · 4 例 · 平均 MBU ≥ 80%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py EngramGateConvBwdOp --describe`


### 通用场景 · 0/4 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-s128-bfloat16` | H 1×128×256 bfloat16 · M=1 · alpha 1×128 float32 · conv_w 4×256 bfloat16 · d=256 · dH 1×128×256 bfloat16 · dY 1×128×256 bfloat16 · dconv_w 4×256 float32 · dk 1×128×256 bfloat16 · drms_w_h 256 float32 · drms_w_v 256 float32 · dv 1×128×256 bfloat16 · eps=1e-06 · k 1×128×256 bfloat16 · rms_w_h 256 bfloat16 · rms_w_v 256 bfloat16 · rrms_h 1×128 float32 · rrms_k 1×128 float32 · rrms_v 1×128 float32 · seq_len=128 · v 1×128×256 bfloat16 · vhat 1×128×256 bfloat16 | — | 未提交 | — | — | — |
| `train-s32-float16` | H 1×32×256 float16 · M=1 · alpha 1×32 float32 · conv_w 4×256 float16 · d=256 · dH 1×32×256 float16 · dY 1×32×256 float16 · dconv_w 4×256 float32 · dk 1×32×256 float16 · drms_w_h 256 float32 · drms_w_v 256 float32 · dv 1×32×256 float16 · eps=1e-06 · k 1×32×256 float16 · rms_w_h 256 float16 · rms_w_v 256 float16 · rrms_h 1×32 float32 · rrms_k 1×32 float32 · rrms_v 1×32 float32 · seq_len=32 · v 1×32×256 float16 · vhat 1×32×256 float16 | — | 未提交 | — | — | — |
| `train-s64-float16` | H 2×64×512 float16 · M=2 · alpha 2×64 float32 · conv_w 4×512 float16 · d=512 · dH 2×64×512 float16 · dY 2×64×512 float16 · dconv_w 4×512 float32 · dk 2×64×512 float16 · drms_w_h 512 float32 · drms_w_v 512 float32 · dv 2×64×512 float16 · eps=1e-06 · k 2×64×512 float16 · rms_w_h 512 float16 · rms_w_v 512 float16 · rrms_h 2×64 float32 · rrms_k 2×64 float32 · rrms_v 2×64 float32 · seq_len=64 · v 2×64×512 float16 · vhat 2×64×512 float16 | — | 未提交 | — | — | — |
| `train-s96-bfloat16` | H 3×96×768 bfloat16 · M=3 · alpha 3×96 float32 · conv_w 4×768 bfloat16 · d=768 · dH 3×96×768 bfloat16 · dY 3×96×768 bfloat16 · dconv_w 4×768 float32 · dk 3×96×768 bfloat16 · drms_w_h 768 float32 · drms_w_v 768 float32 · dv 3×96×768 bfloat16 · eps=1e-06 · k 3×96×768 bfloat16 · rms_w_h 768 bfloat16 · rms_w_v 768 bfloat16 · rrms_h 3×96 float32 · rrms_k 3×96 float32 · rrms_v 3×96 float32 · seq_len=96 · v 3×96×768 bfloat16 · vhat 3×96×768 bfloat16 | — | 未提交 | — | — | — |
