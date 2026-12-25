# FP8QuantPerTokenGroupFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/FP8QuantPerTokenGroupFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lihang · 5 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py FP8QuantPerTokenGroupFwdOp --describe`


### 通用场景 · 0/5 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kv-index-4k-float32` | input_tensor 1×4096×1×128 float32 · output_tensor 1×4096×1×128 float8_e4m3fn · scale_tensor 1×4096×1 float32 | — | 未提交 | — | — | — |
| `kv-index-8k-bfloat16` | input_tensor 1×8192×1×64 bfloat16 · output_tensor 1×8192×1×64 float8_e4m3fn · scale_tensor 1×8192×1 float32 | — | 未提交 | — | — | — |
| `kv-index-8k-float16` | input_tensor 1×8192×1×64 float16 · output_tensor 1×8192×1×64 float8_e4m3fn · scale_tensor 1×8192×1 float32 | — | 未提交 | — | — | — |
| `kv-index-context-chunk-bfloat16` | input_tensor 1×3072×1×128 bfloat16 · output_tensor 1×3072×1×128 float8_e4m3fn · scale_tensor 1×3072×1 float32 | — | 未提交 | — | — | — |
| `kv-index-context-chunk-float16` | input_tensor 1×3072×1×128 float16 · output_tensor 1×3072×1×128 float8_e4m3fn · scale_tensor 1×3072×1 float32 | — | 未提交 | — | — | — |
