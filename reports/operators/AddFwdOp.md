# AddFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/AddFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 guoyihua · 12 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py AddFwdOp --describe`


### 通用场景 · 0/12 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `cnn-feat-broadcast-bfloat16` | alpha=1 · input 16×256×56×56 bfloat16 · other 256×1×1 bfloat16 · output 16×256×56×56 bfloat16 | — | 未提交 | — | — | — |
| `cnn-feat-broadcast-float16` | alpha=1 · input 16×256×56×56 float16 · other 256×1×1 float16 · output 16×256×56×56 float16 | — | 未提交 | — | — | — |
| `cnn-feat-broadcast-float32` | alpha=1 · input 16×256×56×56 float32 · other 256×1×1 float32 · output 16×256×56×56 float32 | — | 未提交 | — | — | — |
| `hidden-state-prefill-bfloat16` | alpha=1 · input 2048×4096 bfloat16 · other 2048×4096 bfloat16 · output 2048×4096 bfloat16 | — | 未提交 | — | — | — |
| `hidden-state-prefill-float16` | alpha=1 · input 2048×4096 float16 · other 2048×4096 float16 · output 2048×4096 float16 | — | 未提交 | — | — | — |
| `hidden-state-prefill-float32` | alpha=1 · input 2048×4096 float32 · other 2048×4096 float32 · output 2048×4096 float32 | — | 未提交 | — | — | — |
| `linear-bias-bfloat16` | alpha=1 · input 1024×4096 bfloat16 · other 1×4096 bfloat16 · output 1024×4096 bfloat16 | — | 未提交 | — | — | — |
| `linear-bias-float16` | alpha=1 · input 1024×4096 float16 · other 1×4096 float16 · output 1024×4096 float16 | — | 未提交 | — | — | — |
| `linear-bias-float32` | alpha=1 · input 1024×4096 float32 · other 1×4096 float32 · output 1024×4096 float32 | — | 未提交 | — | — | — |
| `llama-7b-ffn-bfloat16` | alpha=1 · input 1024×11008 bfloat16 · other 1024×11008 bfloat16 · output 1024×11008 bfloat16 | — | 未提交 | — | — | — |
| `llama-7b-ffn-float16` | alpha=1 · input 1024×11008 float16 · other 1024×11008 float16 · output 1024×11008 float16 | — | 未提交 | — | — | — |
| `llama-7b-ffn-float32` | alpha=1 · input 1024×11008 float32 · other 1024×11008 float32 · output 1024×11008 float32 | — | 未提交 | — | — | — |
