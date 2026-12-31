# ChainSpeculativeSamplingFwdOp

[项目进度](../README.md) · [提交材料 2a5329e4](https://github.com/Teeeio/advanced_compiler_agent/tree/2a5329e4455813e600580227788ec06331768734/operators/ChainSpeculativeSamplingFwdOp/submission) · 2026-12-29

[![ChainSpeculativeSamplingFwdOp · MBU 与用例覆盖](../versions/ChainSpeculativeSamplingFwdOp/2a5329e4455813e600580227788ec06331768734.svg)](../versions/ChainSpeculativeSamplingFwdOp/2a5329e4455813e600580227788ec06331768734.svg)

**自动摘录**　本轮　S1 迁移提交：收录最佳实现快照（旧交付 ChainSpeculativeSamplingFwdOp… · 下一步　按新仓官方 7 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 lvpanhao · AscendNPU-IR

**本轮未实测**　共 7 例待验证，尚无正确性或性能结论。

**下一步**　按新仓官方 7 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。

**提交说明**　S1 迁移提交：收录最佳实现快照（旧交付 ChainSpeculativeSamplingFwdOp r1_fold_simd 采纳版，含 chain_speculative_sampling.py 与 perf_opt 内核），路线 AscendNPU-IR；尚未在新仓 950PR 开发环境复验。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 共 2 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-mtp-n1` | draft_probs 64×1×129280 float32 · draft_token_ids 64×1 int32 · num_accepted 64 int32 · offset 1 int64 · output_token_ids 64×2 int32 · seed 1 int64 · target_probs 64×2×129280 float32 | — | 未提交 | — | — | — |
| `ds-v3-mtp-n3` | draft_probs 64×3×129280 float32 · draft_token_ids 64×3 int32 · num_accepted 64 int32 · offset 1 int64 · output_token_ids 64×4 int32 · seed 1 int64 · target_probs 64×4×129280 float32 | — | 未提交 | — | — | — |

### Llama 8B · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b16-n4` | draft_probs 16×4×128256 float32 · draft_token_ids 16×4 int32 · num_accepted 16 int32 · offset 1 int64 · output_token_ids 16×5 int32 · seed 1 int64 · target_probs 16×5×128256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b17-n8` | draft_probs 17×8×128256 float32 · draft_token_ids 17×8 int32 · num_accepted 17 int32 · offset 1 int64 · output_token_ids 17×9 int32 · seed 1 int64 · target_probs 17×9×128256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b64-n4` | draft_probs 64×4×128256 float32 · draft_token_ids 64×4 int32 · num_accepted 64 int32 · offset 1 int64 · output_token_ids 64×5 int32 · seed 1 int64 · target_probs 64×5×128256 float32 | — | 未提交 | — | — | — |

### 通用场景 · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama2-7b-b256-n1` | draft_probs 256×1×32000 float32 · draft_token_ids 256×1 int32 · num_accepted 256 int32 · offset 1 int64 · output_token_ids 256×2 int32 · seed 1 int64 · target_probs 256×2×32000 float32 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-eagle-n5` | draft_probs 32×5×151936 float32 · draft_token_ids 32×5 int32 · num_accepted 32 int32 · offset 1 int64 · output_token_ids 32×6 int32 · seed 1 int64 · target_probs 32×6×151936 float32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

本阶段尚未形成经验。
