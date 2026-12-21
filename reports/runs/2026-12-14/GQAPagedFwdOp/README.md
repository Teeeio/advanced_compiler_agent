# GQAPagedFwdOp 留痕（2026-12-14）

- 判定：`failed`（MFU 49.45%，达标线 80%）
- 代表用例：`llama-8b-float16-float16`
- 口径：kernel-only（ffts duration 并集，排除 host gap）+ read-flush
- 分母：`372.1 TFLOPS / HBM 1486.0 GB/s / read 1609.9 GB/s`
- 本轮：参考值与行和宽访存、QK 与 drain 独占 Stage、深流水与 L1 版本匹配（1.4191 ms / MFU 49.45% / MBU 9.01%）
