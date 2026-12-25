# TopKTopPMaskFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/TopKTopPMaskFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lihang · 8 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py TopKTopPMaskFwdOp --describe`


### 通用场景 · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deepseek-v3-b100-bfloat16` | k 100 int32 · logits 100×129280 bfloat16 · masked_logits 100×129280 bfloat16 · p 100 float32 | — | 未提交 | — | — | — |
| `gpt2-b17-mixed-float16` | k 17 int32 · logits 17×50257 float16 · masked_logits 17×50257 float16 · p 17 float32 | — | 未提交 | — | — | — |

### Llama 8B · 0/5 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1-bfloat16` | k 1 int32 · logits 1×128256 bfloat16 · masked_logits 1×128256 bfloat16 · p 1 float32 | — | 未提交 | — | — | — |
| `llama-8b-b1-float32` | k 1 int32 · logits 1×128256 float32 · masked_logits 1×128256 float32 · p 1 float32 | — | 未提交 | — | — | — |
| `llama-8b-b256-bfloat16` | k 256 int32 · logits 256×128256 bfloat16 · masked_logits 256×128256 bfloat16 · p 256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b256-float16` | k 256 int32 · logits 256×128256 float16 · masked_logits 256×128256 float16 · p 256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b64-bfloat16` | k 64 int32 · logits 64×128256 bfloat16 · masked_logits 64×128256 bfloat16 · p 64 float32 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128-bfloat16` | k 128 int32 · logits 128×151936 bfloat16 · masked_logits 128×151936 bfloat16 · p 128 float32 | — | 未提交 | — | — | — |
