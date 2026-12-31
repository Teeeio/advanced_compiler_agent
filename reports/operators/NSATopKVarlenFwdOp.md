# NSATopKVarlenFwdOp

[项目进度](../README.md) · [提交材料 b0845540](https://github.com/Teeeio/advanced_compiler_agent/tree/b0845540a099e1472c386c219bef4598f8a15e02/operators/NSATopKVarlenFwdOp/submission) · 2026-12-29

[![NSATopKVarlenFwdOp · MBU 与用例覆盖](../versions/NSATopKVarlenFwdOp/b0845540a099e1472c386c219bef4598f8a15e02.svg)](../versions/NSATopKVarlenFwdOp/b0845540a099e1472c386c219bef4598f8a15e02.svg)

**自动摘录**　本轮　12-04 版 NSA varlen top-k attention… · 下一步　在官方环境验证 10 例并先计时 prefill-long-context-bfloat16…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 10 例待验证，尚无正确性或性能结论。

**下一步**　在官方环境验证 10 例并先计时 prefill-long-context-bfloat16、prefill-8x1k-bfloat16；确认新口径差距后按计划转 OpenTileIR。

**提交说明**　12-04 版 NSA varlen top-k attention 移植实现（nsa_topk_varlen.py，依赖 nsa_common）。历史开发口径 10 例 MFU events 3.314% / cont 4.087%，MBU events 7.32% / cont 9.81%（旧峰值）；最好 prefill-long-context 7.31%，差 11.6× 到 90%。尚未按新规范复测。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 10 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-4x1k-bfloat16` | block_indices 4096×2×16 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 128×2×128 bfloat16 · offsets 5 int32 · q 4096×32×128 bfloat16 · scale=1.0 · selected_block_num=16 · token_indices 4096×2 int32 | — | 未提交 | — | — | — |
| `prefill-4x1k-float16` | block_indices 4096×2×16 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 128×2×128 float16 · offsets 5 int32 · q 4096×32×128 float16 · scale=1.0 · selected_block_num=16 · token_indices 4096×2 int32 | — | 未提交 | — | — | — |
| `prefill-8x1k-bfloat16` | block_indices 8192×2×16 int32 · bs=32 · chunk_offsets 9 int32 · k_cmp 256×2×128 bfloat16 · offsets 9 int32 · q 8192×32×128 bfloat16 · scale=1.0 · selected_block_num=16 · token_indices 8192×2 int32 | — | 未提交 | — | — | — |
| `prefill-8x1k-float16` | block_indices 8192×2×16 int32 · bs=32 · chunk_offsets 9 int32 · k_cmp 256×2×128 float16 · offsets 9 int32 · q 8192×32×128 float16 · scale=1.0 · selected_block_num=16 · token_indices 8192×2 int32 | — | 未提交 | — | — | — |
| `prefill-long-context-bfloat16` | block_indices 16384×2×32 int32 · bs=64 · chunk_offsets 2 int32 · k_cmp 256×2×128 bfloat16 · offsets 2 int32 · q 16384×32×128 bfloat16 · scale=0.08838834764831845 · selected_block_num=32 · token_indices 16384×2 int32 | — | 未提交 | — | — | — |
| `prefill-long-context-float16` | block_indices 16384×2×32 int32 · bs=64 · chunk_offsets 2 int32 · k_cmp 256×2×128 float16 · offsets 2 int32 · q 16384×32×128 float16 · scale=0.08838834764831845 · selected_block_num=32 · token_indices 16384×2 int32 | — | 未提交 | — | — | — |
| `prefill-ragged-bfloat16` | block_indices 5153×2×16 int32 · bs=32 · chunk_offsets 4 int32 · k_cmp 163×2×128 bfloat16 · offsets 4 int32 · q 5153×32×128 bfloat16 · scale=0.08838834764831845 · selected_block_num=16 · token_indices 5153×2 int32 | — | 未提交 | — | — | — |
| `prefill-ragged-float16` | block_indices 5153×2×16 int32 · bs=32 · chunk_offsets 4 int32 · k_cmp 163×2×128 float16 · offsets 4 int32 · q 5153×32×128 float16 · scale=0.08838834764831845 · selected_block_num=16 · token_indices 5153×2 int32 | — | 未提交 | — | — | — |
| `prefill-wide-gqa-bfloat16` | block_indices 8192×2×8 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 256×2×64 bfloat16 · offsets 5 int32 · q 8192×64×64 bfloat16 · scale=0.125 · selected_block_num=8 · token_indices 8192×2 int32 | — | 未提交 | — | — | — |
| `prefill-wide-gqa-float16` | block_indices 8192×2×8 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 256×2×64 float16 · offsets 5 int32 · q 8192×64×64 float16 · scale=0.125 · selected_block_num=8 · token_indices 8192×2 int32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`NSATopKVarlenFwdOp` 为 NSA varlen top-k attention 的 950PR 移植版（`nsa_topk_varlen.py`，共享 `nsa_common.py` 中的公共函数/常量）。当前实现与库内移植版一致，未做本轮独立算子级调优；输入为 varlen 序列的 prefill/ragged/wide-gqa/long-context 场景，核心计算为按 top-k 选择的稀疏 attention。

### 实测结果

历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s，bench5，10/10 verified，12-04）：平均 MFU events **3.314%** / cont **4.087%**，MBU events **7.32%** / cont **9.81%**；最好用例 `prefill-long-context-bfloat16` MFU 7.31%（22.1 TFLOP/s）。manifest 算术强度 31.5–247.8 FLOP/B，roofline 上限 16.6%–100%：`prefill-8x1k` 上限 16.6% 当前 1.40%，`prefill-long-context` 上限 100% 当前 7.31%，需 11.6× 才能到 90%。

### 局限与回退

- 当前是库内移植版，未做针对 top-k 选择、稀疏 gather 或 Cube 复用的深度优化；多数小 AI 用例被 roofline 直接排除 90%。
- 依赖共享 `nsa_common.py` 与 call_spec；未在本候选包内重复（属于公共模块）。
- 尚未按新 3/15/1 GiB 协议复测。

### 下一步

先用官方 runner 验证 10 例并计时 `prefill-long-context-bfloat16` 与 `prefill-8x1k-bfloat16` 建立 S2 基线；随后重点优化 long-context（90% 可行但差 11.6×）或按路线计划转 OpenTileIR。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
