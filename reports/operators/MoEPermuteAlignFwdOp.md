# MoEPermuteAlignFwdOp

[项目进度](../README.md) · [提交材料 c02a0074](https://github.com/Teeeio/advanced_compiler_agent/tree/c02a00745e99d1028f28049cdfaeeff267168818/operators/MoEPermuteAlignFwdOp/submission) · 2026-12-29

[![MoEPermuteAlignFwdOp · MBU 与用例覆盖](../versions/MoEPermuteAlignFwdOp/c02a00745e99d1028f28049cdfaeeff267168818.svg)](../versions/MoEPermuteAlignFwdOp/c02a00745e99d1028f28049cdfaeeff267168818.svg)

**自动摘录**　本轮　S1 迁移提交：收录最佳实现快照（旧交付 MoEPermuteAlignFwdOp r6 生产版，含… · 下一步　按新仓官方 12 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 lvpanhao · AscendNPU-IR

**本轮未实测**　共 12 例待验证，尚无正确性或性能结论。

**下一步**　按新仓官方 12 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。

**提交说明**　S1 迁移提交：收录最佳实现快照（旧交付 MoEPermuteAlignFwdOp r6 生产版，含 moe_permute_align.py 与 _make_*_kernel.py），路线 AscendNPU-IR；尚未在新仓 950PR 开发环境复验。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 共 4 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-t1` | block_size=64 · expert_ids 254 int32 · num_experts=256 · num_tokens_post_pad 1 int32 · sorted_token_ids 16199 int32 · topk_ids 1×8 int32 | — | 未提交 | — | — | — |
| `ds-v3-t32` | block_size=64 · expert_ids 257 int32 · num_experts=256 · num_tokens_post_pad 1 int32 · sorted_token_ids 16447 int32 · topk_ids 32×8 int32 | — | 未提交 | — | — | — |
| `ds-v3-t4096` | block_size=64 · expert_ids 765 int32 · num_experts=256 · num_tokens_post_pad 1 int32 · sorted_token_ids 48959 int32 · topk_ids 4096×8 int32 | — | 未提交 | — | — | — |
| `ds-v3-t512` | block_size=64 · expert_ids 317 int32 · num_experts=256 · num_tokens_post_pad 1 int32 · sorted_token_ids 20287 int32 · topk_ids 512×8 int32 | — | 未提交 | — | — | — |

### Kimi K2 · 共 4 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-t1` | block_size=64 · expert_ids 380 int32 · num_experts=384 · num_tokens_post_pad 1 int32 · sorted_token_ids 24263 int32 · topk_ids 1×8 int32 | — | 未提交 | — | — | — |
| `kimi-k2-t32` | block_size=64 · expert_ids 383 int32 · num_experts=384 · num_tokens_post_pad 1 int32 · sorted_token_ids 24511 int32 · topk_ids 32×8 int32 | — | 未提交 | — | — | — |
| `kimi-k2-t4096` | block_size=64 · expert_ids 891 int32 · num_experts=384 · num_tokens_post_pad 1 int32 · sorted_token_ids 57023 int32 · topk_ids 4096×8 int32 | — | 未提交 | — | — | — |
| `kimi-k2-t512` | block_size=64 · expert_ids 443 int32 · num_experts=384 · num_tokens_post_pad 1 int32 · sorted_token_ids 28351 int32 · topk_ids 512×8 int32 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 4 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t1` | block_size=64 · expert_ids 128 int32 · num_experts=128 · num_tokens_post_pad 1 int32 · sorted_token_ids 8135 int32 · topk_ids 1×8 int32 | — | 未提交 | — | — | — |
| `qwen3-235b-t32` | block_size=64 · expert_ids 131 int32 · num_experts=128 · num_tokens_post_pad 1 int32 · sorted_token_ids 8383 int32 · topk_ids 32×8 int32 | — | 未提交 | — | — | — |
| `qwen3-235b-t4096` | block_size=64 · expert_ids 639 int32 · num_experts=128 · num_tokens_post_pad 1 int32 · sorted_token_ids 40895 int32 · topk_ids 4096×8 int32 | — | 未提交 | — | — | — |
| `qwen3-235b-t512` | block_size=64 · expert_ids 191 int32 · num_experts=128 · num_tokens_post_pad 1 int32 · sorted_token_ids 12223 int32 · topk_ids 512×8 int32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

本阶段尚未形成经验。
