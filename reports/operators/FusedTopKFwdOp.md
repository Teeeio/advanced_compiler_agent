# FusedTopKFwdOp

[项目进度](../README.md) · [提交材料 1eb1c0ed](https://github.com/Teeeio/advanced_compiler_agent/tree/1eb1c0edb05b6a308dcedbf376506c2bbdd1c0ec/operators/FusedTopKFwdOp/submission) · 2026-12-29

[![FusedTopKFwdOp · MBU 与用例覆盖](../versions/FusedTopKFwdOp/1eb1c0edb05b6a308dcedbf376506c2bbdd1c0ec.svg)](../versions/FusedTopKFwdOp/1eb1c0edb05b6a308dcedbf376506c2bbdd1c0ec.svg)

**自动摘录**　本轮　12-01 版 FusedTopK 实现（v0.1.0 Ascend tuned 版 + grid 上限… · 下一步　先在官方环境验证 17 例中代表用例 kimi-k2-t4096-bfloat16 与…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 17 例待验证，尚无正确性或性能结论。

**下一步**　先在官方环境验证 17 例中代表用例 kimi-k2-t4096-bfloat16 与 ds-v3-grouped-t1-bfloat16，并按 3/15/1 GiB 协议计时；若主机地板主导则按计划转 OpenTileIR。

**提交说明**　12-01 版 FusedTopK 实现（v0.1.0 Ascend tuned 版 + grid 上限 64→256）。历史开发口径 17 例 MBU events 1.27% / cont 1.56%，MFU events 0.036% / cont 0.045%；14/17 例 kernel 仅 1.6–7 µs，被 ~20–27 µs 主机发射地板稀释。尚未按新规范复测。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 共 6 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-grouped-t1-bfloat16` | correction_bias 256 float32 · gating_output 1×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 1×8 int32 · topk_weights 1×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t32-bfloat16` | correction_bias 256 float32 · gating_output 32×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 32×8 int32 · topk_weights 32×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t4096-bfloat16` | correction_bias 256 float32 · gating_output 4096×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t64-bfloat16` | correction_bias 256 float32 · gating_output 64×256 bfloat16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 64×8 int32 · topk_weights 64×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t64-float16` | correction_bias 256 float32 · gating_output 64×256 float16 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 64×8 int32 · topk_weights 64×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-grouped-t64-float32` | correction_bias 256 float32 · gating_output 64×256 float32 · num_expert_group=8 · renormalize=True · routed_scaling_factor=2.5 · scoring_func=sigmoid · top_k=8 · topk_group=4 · topk_ids 64×8 int32 · topk_weights 64×8 float32 | — | 未提交 | — | — | — |

### Kimi K2 · 共 6 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-t32-bfloat16` | gating_output 32×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 32×8 int32 · topk_weights 32×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t4096-bfloat16` | gating_output 4096×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bfloat16` | gating_output 512×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bias-bfloat16` | correction_bias 384 float32 · gating_output 512×384 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bias-float16` | correction_bias 384 float32 · gating_output 512×384 float16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `kimi-k2-t512-bias-float32` | correction_bias 384 float32 · gating_output 512×384 float32 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=sigmoid · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 5 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t32-bfloat16` | gating_output 32×128 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 32×8 int32 · topk_weights 32×8 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-t4096-bfloat16` | gating_output 4096×128 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 4096×8 int32 · topk_weights 4096×8 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-t512-bfloat16` | gating_output 512×128 bfloat16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-t512-float16` | gating_output 512×128 float16 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |
| `qwen3-235b-t512-float32` | gating_output 512×128 float32 · num_expert_group=1 · renormalize=True · routed_scaling_factor=1.0 · scoring_func=softmax · top_k=8 · topk_group=1 · topk_ids 512×8 int32 · topk_weights 512×8 float32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`FusedTopKFwdOp` 为 MoE 路由的融合 top-k 选择（含可选 bias）。当前实现来自库内 v0.1.0 Ascend tuned 版本，本轮唯一有效改动是 `_MAX_BLOCKS` 上限 64→256，使 T=4096 的大用例能并行铺满更多 block（kernel 1.30–1.48×）；其余 6 个结构改动（如分组路由改写、fused 归约等）均实测否决，保留原结构。算子 manifest 算术强度仅 4.5–7.2 FLOP/B，瓶颈是 top-k 选择段 SIMT ALU/延迟与主机发射地板，而非 FLOP。

### 实测结果

历史开发口径（旧峰值，bench5，17/17 verified，12-01 最终评估）：平均 MFU events **0.036%** / cont **0.045%**，MBU events **1.27%** / cont **1.56%**（旧交付 MANIFEST 记录的 0.0287/0.0382、1.0/1.32 为更早一轮测量）；最高用例 `kimi-k2-t4096-bfloat16` 6.74% / 6.85% MBU（kernel 本体折算最高 11.6%）。14/17 例 kernel 本体仅 1.6–7 µs，events 含 ~20–27 µs 主机发射地板（23–30 µs 读数），只有 3 个 T=4096 用例反映设备表现。pytest 64 passed / 3 failed（3 个为改动前即存在的 E=100/33 非 32 倍数 CUDA fallback 用例）。

### 局限与回退

- 主机发射地板占主导，单靠 kernel 改动无法把平均值推到 90% MBU；小 T 用例需要改变调用方式/减少 launch 才可能有数量级变化。
- `_MAX_BLOCKS=256` 改动惠及大 T，但小 T 用例无收益且 grid 上限过高时无副作用；保留原 fallback 路径。
- 尚未按新 3/15/1 GiB 协议复测；新峰值 1.6 TB/s 下历史 MBU 数值还需按官方时延重算。

### 下一步

用官方 runner 验证 17 例并计时 `kimi-k2-t4096-bfloat16` 与 `ds-v3-grouped-t1-bfloat16`；确认新口径下是否仍被主机地板主导，再决定是否转 OpenTileIR 做多行融合/批量 kernel。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
