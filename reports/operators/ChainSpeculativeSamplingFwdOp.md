# ChainSpeculativeSamplingFwdOp

[项目进度](../README.md) · [提交材料 6f581e75](https://github.com/Teeeio/advanced_compiler_agent/tree/6f581e75cbd779524a3b33a50a71b6abe8d8f50f/operators/ChainSpeculativeSamplingFwdOp/submission) · 2026-12-31

[![ChainSpeculativeSamplingFwdOp · MBU 与用例覆盖](../versions/ChainSpeculativeSamplingFwdOp/6f581e75cbd779524a3b33a50a71b6abe8d8f50f.svg)](../versions/ChainSpeculativeSamplingFwdOp/6f581e75cbd779524a3b33a50a71b6abe8d8f50f.svg)

**自动摘录**　本轮　优化 chain_sampling：早停多候选拒绝采样（K=16），B&gt;=32 单核融合… · 下一步　继续优化大 batch 单核选择/扫描与小 batch 选择并行度；同时推进 OpenTile 后端…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 待技术复核** · 负责人 lvpanhao · OpenTileIR

**本轮验证**　共 7 例，正确性通过 7 例。

**平均 MBU 27.544%**，距 90% 目标还差 62.456 个百分点。

已测 7 例中，0 例的 MBU 达到 90%。最低的两例依次为 `llama-8b-b16-n4`（15.988%）、`llama-8b-b17-n8`（17.533%）。

**下一步**　继续优化大 batch 单核选择/扫描与小 batch 选择并行度；同时推进 OpenTile 后端 cache hint/双缓冲正式支持与双向按需早停（当前被 OpenTileIR ub.poison CFG 限制阻塞），提升 MBU 后重采 3/15 证据。

**提交说明**　OpenTileIR 路线；优化 chain_sampling：早停多候选拒绝采样（K=16），B>=32 单核融合 _chain_fused（v9 大 batch 扫描块提升到 8192，V<=32768 用 4096，减少扫描/选择循环与块开销），B<=17 走目标行 grid(B,G) tsum + chunk 和选择；verify 已拒绝后用 if alive==1 跳过后续读取/PRNG。标准环境官方 3/15 采集 7 例 measured，7/7 Custom 通过，平均 MBU 27.544%（v8 24.590%，目标 90%），平均延迟 51.76µs。

[本路线历史最佳 27.544%](https://github.com/Teeeio/advanced_compiler_agent/commit/6f581e75cbd779524a3b33a50a71b6abe8d8f50f)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 2/2 · MBU 33.621%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-mtp-n1` | draft_probs 64×1×129280 float32 · draft_token_ids 64×1 int32 · num_accepted 64 int32 · offset 1 int64 · output_token_ids 64×2 int32 · seed 1 int64 · target_probs 64×2×129280 float32 | 1.186e+05 | OpenTileIR-triton | 67.544 | 30.626% | -59.374 |
| `ds-v3-mtp-n3` | draft_probs 64×3×129280 float32 · draft_token_ids 64×3 int32 · num_accepted 64 int32 · offset 1 int64 · output_token_ids 64×4 int32 · seed 1 int64 · target_probs 64×4×129280 float32 | 1.289e+05 | OpenTileIR-triton | 56.497 | 36.616% | -53.384 |

### Llama 8B · 性能已测 3/3 · MBU 21.628%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b16-n4` | draft_probs 16×4×128256 float32 · draft_token_ids 16×4 int32 · num_accepted 16 int32 · offset 1 int64 · output_token_ids 16×5 int32 · seed 1 int64 · target_probs 16×5×128256 float32 | 1.205e+05 | OpenTileIR-triton | 32.094 | 15.988% | -74.012 |
| `llama-8b-b17-n8` | draft_probs 17×8×128256 float32 · draft_token_ids 17×8 int32 · num_accepted 17 int32 · offset 1 int64 · output_token_ids 17×9 int32 · seed 1 int64 · target_probs 17×9×128256 float32 | 1.239e+05 | OpenTileIR-triton | 31.097 | 17.533% | -72.467 |
| `llama-8b-b64-n4` | draft_probs 64×4×128256 float32 · draft_token_ids 64×4 int32 · num_accepted 64 int32 · offset 1 int64 · output_token_ids 64×5 int32 · seed 1 int64 · target_probs 64×5×128256 float32 | 1.244e+05 | OpenTileIR-triton | 65.442 | 31.362% | -58.638 |

### 通用场景 · 性能已测 1/1 · MBU 28.514%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama2-7b-b256-n1` | draft_probs 256×1×32000 float32 · draft_token_ids 256×1 int32 · num_accepted 256 int32 · offset 1 int64 · output_token_ids 256×2 int32 · seed 1 int64 · target_probs 256×2×32000 float32 | 3.143e+04 | OpenTileIR-triton | 71.838 | 28.514% | -61.486 |

### Qwen3-235B · 性能已测 1/1 · MBU 32.172%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-eagle-n5` | draft_probs 32×5×151936 float32 · draft_token_ids 32×5 int32 · num_accepted 32 int32 · offset 1 int64 · output_token_ids 32×6 int32 · seed 1 int64 · target_probs 32×6×151936 float32 | 1.492e+05 | OpenTileIR-triton | 37.786 | 32.172% | -57.828 |

## 提交者的分析与经验

本阶段尚未形成经验。
