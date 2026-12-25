# SamplingFromProbsFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/SamplingFromProbsFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 duanyingjun · 7 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py SamplingFromProbsFwdOp --describe`


### DeepSeek-V3 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-b17` | offset 1 int64 · probs 17×129280 float32 · samples 17 int32 · seed 1 int64 | — | 未提交 | — | — | — |

### GPT-OSS-120B · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-b64` | offset 1 int64 · probs 64×201088 float32 · samples 64 int32 · seed 1 int64 | — | 未提交 | — | — | — |

### Llama 8B · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1` | offset 1 int64 · probs 1×128256 float32 · samples 1 int32 · seed 1 int64 | — | 未提交 | — | — | — |
| `llama-8b-b256` | offset 1 int64 · probs 256×128256 float32 · samples 256 int32 · seed 1 int64 | — | 未提交 | — | — | — |
| `llama-8b-b64` | offset 1 int64 · probs 64×128256 float32 · samples 64 int32 · seed 1 int64 | — | 未提交 | — | — | — |

### 通用场景 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama2-7b-b100` | offset 1 int64 · probs 100×32000 float32 · samples 100 int32 · seed 1 int64 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128` | offset 1 int64 · probs 128×151936 float32 · samples 128 int32 · seed 1 int64 | — | 未提交 | — | — | — |
