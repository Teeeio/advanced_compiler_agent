# CausalConv1dUpdateFwdOp 留痕（2026-12-16）

- 判定：`direct`（**已达标**，MBU 94.54% ≥ 90%）
- 代表用例：`mamba2-2.7b-decode-b256-bfloat16`
- 口径：kernel-only（ffts duration 并集，排除 host gap）+ read-flush
- 分母：`372.2 TFLOPS / HBM 1490.3 GB/s / read 1616.0 GB/s`
- 本轮：位宽翻倍（bf16 成对 → int32）+ rows 8→16（0.0148 ms / MBU 94.54%）
