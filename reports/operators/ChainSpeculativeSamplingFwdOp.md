# ChainSpeculativeSamplingFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/ChainSpeculativeSamplingFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 lvpanhao · 7 例 · 平均 MBU ≥ 90%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py ChainSpeculativeSamplingFwdOp --describe`


### DeepSeek-V3 · 0/2 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-mtp-n1` | draft_probs 64×1×129280 float32 · draft_token_ids 64×1 int32 · num_accepted 64 int32 · offset 1 int64 · output_token_ids 64×2 int32 · seed 1 int64 · target_probs 64×2×129280 float32 | — | 未提交 | — | — | — |
| `ds-v3-mtp-n3` | draft_probs 64×3×129280 float32 · draft_token_ids 64×3 int32 · num_accepted 64 int32 · offset 1 int64 · output_token_ids 64×4 int32 · seed 1 int64 · target_probs 64×4×129280 float32 | — | 未提交 | — | — | — |

### Llama 8B · 0/3 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b16-n4` | draft_probs 16×4×128256 float32 · draft_token_ids 16×4 int32 · num_accepted 16 int32 · offset 1 int64 · output_token_ids 16×5 int32 · seed 1 int64 · target_probs 16×5×128256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b17-n8` | draft_probs 17×8×128256 float32 · draft_token_ids 17×8 int32 · num_accepted 17 int32 · offset 1 int64 · output_token_ids 17×9 int32 · seed 1 int64 · target_probs 17×9×128256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b64-n4` | draft_probs 64×4×128256 float32 · draft_token_ids 64×4 int32 · num_accepted 64 int32 · offset 1 int64 · output_token_ids 64×5 int32 · seed 1 int64 · target_probs 64×5×128256 float32 | — | 未提交 | — | — | — |

### 通用场景 · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama2-7b-b256-n1` | draft_probs 256×1×32000 float32 · draft_token_ids 256×1 int32 · num_accepted 256 int32 · offset 1 int64 · output_token_ids 256×2 int32 · seed 1 int64 · target_probs 256×2×32000 float32 | — | 未提交 | — | — | — |

### Qwen3-235B · 0/1 已测 · MBU 待补齐

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-eagle-n5` | draft_probs 32×5×151936 float32 · draft_token_ids 32×5 int32 · num_accepted 32 int32 · offset 1 int64 · output_token_ids 32×6 int32 · seed 1 int64 · target_probs 32×6×151936 float32 | — | 未提交 | — | — | — |
