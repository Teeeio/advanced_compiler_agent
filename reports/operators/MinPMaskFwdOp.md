# MinPMaskFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/MinPMaskFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 liqianrui · 8 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py MinPMaskFwdOp --describe`


### 通用场景 · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deepseek-v3-b17-bfloat16` | logits 17×129280 bfloat16 · masked_logits 17×129280 bfloat16 · min_p 17 float32 | — | 未提交 | — | — | — |
| `llama2-7b-b100-float16` | logits 100×32000 float16 · masked_logits 100×32000 float16 · min_p 100 float32 | — | 未提交 | — | — | — |

### Llama 8B · 0/5 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1-bfloat16` | logits 1×128256 bfloat16 · masked_logits 1×128256 bfloat16 · min_p 1 float32 | — | 未提交 | — | — | — |
| `llama-8b-b1-float32` | logits 1×128256 float32 · masked_logits 1×128256 float32 · min_p 1 float32 | — | 未提交 | — | — | — |
| `llama-8b-b256-bfloat16` | logits 256×128256 bfloat16 · masked_logits 256×128256 bfloat16 · min_p 256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b256-float16` | logits 256×128256 float16 · masked_logits 256×128256 float16 · min_p 256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b64-bfloat16` | logits 64×128256 bfloat16 · masked_logits 64×128256 bfloat16 · min_p 64 float32 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128-bfloat16` | logits 128×151936 bfloat16 · masked_logits 128×151936 bfloat16 · min_p 128 float32 | — | 未提交 | — | — | — |
