# NSATopKVarlenFwdOp

[项目进度](../README.md) · [提交材料 13bff7ed](https://github.com/Teeeio/advanced_compiler_agent/tree/13bff7ed291c5287b9832d343d91743ca9539dc8/operators/NSATopKVarlenFwdOp/submission) · 2026-12-31

[![NSATopKVarlenFwdOp · MBU 与用例覆盖](../versions/NSATopKVarlenFwdOp/13bff7ed291c5287b9832d343d91743ca9539dc8.svg)](../versions/NSATopKVarlenFwdOp/13bff7ed291c5287b9832d343d91743ca9539dc8.svg)

**自动摘录**　本轮　OpenTileIR/Triton 迁移实现，官方 10/10 verify 全输出 PASS（本提交为 S2… · 下一步　按仓库协议补测代表用例后升级 S3；继续拆分 importance 与 topk 开销并评估并行调度

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S2 正确性验证 · 推进中** · 负责人 yihuace · OpenTileIR · 用例版本 `nsa-topk-a40-legacy`

**本轮验证**　共 10 例，正确性通过 10 例。

尚无性能实测，无法计算 10 例的平均 MBU。

**下一步**　按仓库协议补测代表用例后升级 S3；继续拆分 importance 与 topk 开销并评估并行调度。

**提交说明**　OpenTileIR/Triton 迁移实现，官方 10/10 verify 全输出 PASS（本提交为 S2 正确性证据）；本地开发口径平均 MBU 3.905%、MFU 1.372%，未按仓库 3/15/1GiB 协议采集，不宣称达标。

## 逐例记录

开发记录每例取样本耗时的中位数，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 10 例 · 暂无性能实测

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-8x1k-float16` | block_indices 8192×2×16 int32 · bs=32 · chunk_offsets 9 int32 · k_cmp 256×2×128 float16 · offsets 9 int32 · q 8192×32×128 float16 · scale=1.0 · selected_block_num=16 · token_indices 8192×2 int32 | 0 | 正确性通过 | — | — | — |
| `prefill-8x1k-bfloat16` | block_indices 8192×2×16 int32 · bs=32 · chunk_offsets 9 int32 · k_cmp 256×2×128 bfloat16 · offsets 9 int32 · q 8192×32×128 bfloat16 · scale=1.0 · selected_block_num=16 · token_indices 8192×2 int32 | 0 | 正确性通过 | — | — | — |
| `prefill-4x1k-float16` | block_indices 4096×2×16 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 128×2×128 float16 · offsets 5 int32 · q 4096×32×128 float16 · scale=1.0 · selected_block_num=16 · token_indices 4096×2 int32 | 17 | 正确性通过 | — | — | — |
| `prefill-4x1k-bfloat16` | block_indices 4096×2×16 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 128×2×128 bfloat16 · offsets 5 int32 · q 4096×32×128 bfloat16 · scale=1.0 · selected_block_num=16 · token_indices 4096×2 int32 | 0 | 正确性通过 | — | — | — |
| `prefill-ragged-float16` | block_indices 5153×2×16 int32 · bs=32 · chunk_offsets 4 int32 · k_cmp 163×2×128 float16 · offsets 4 int32 · q 5153×32×128 float16 · scale=0.08838834764831845 · selected_block_num=16 · token_indices 5153×2 int32 | 0 | 正确性通过 | — | — | — |
| `prefill-ragged-bfloat16` | block_indices 5153×2×16 int32 · bs=32 · chunk_offsets 4 int32 · k_cmp 163×2×128 bfloat16 · offsets 4 int32 · q 5153×32×128 bfloat16 · scale=0.08838834764831845 · selected_block_num=16 · token_indices 5153×2 int32 | 7 | 正确性通过 | — | — | — |
| `prefill-long-context-float16` | block_indices 16384×2×32 int32 · bs=64 · chunk_offsets 2 int32 · k_cmp 256×2×128 float16 · offsets 2 int32 · q 16384×32×128 float16 · scale=0.08838834764831845 · selected_block_num=32 · token_indices 16384×2 int32 | 129 | 正确性通过 | — | — | — |
| `prefill-long-context-bfloat16` | block_indices 16384×2×32 int32 · bs=64 · chunk_offsets 2 int32 · k_cmp 256×2×128 bfloat16 · offsets 2 int32 · q 16384×32×128 bfloat16 · scale=0.08838834764831845 · selected_block_num=32 · token_indices 16384×2 int32 | 171 | 正确性通过 | — | — | — |
| `prefill-wide-gqa-float16` | block_indices 8192×2×8 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 256×2×64 float16 · offsets 5 int32 · q 8192×64×64 float16 · scale=0.125 · selected_block_num=8 · token_indices 8192×2 int32 | 0 | 正确性通过 | — | — | — |
| `prefill-wide-gqa-bfloat16` | block_indices 8192×2×8 int32 · bs=32 · chunk_offsets 5 int32 · k_cmp 256×2×64 bfloat16 · offsets 5 int32 · q 8192×64×64 bfloat16 · scale=0.125 · selected_block_num=8 · token_indices 8192×2 int32 | 0 | 正确性通过 | — | — | — |

## 提交者的分析与经验

### NSATopKVarlenFwdOp · OpenTileIR 经验

### 优化原理

使用 Triton 实现 importance 与 top-k 两阶段路径；importance 阶段按 pair 方式共享部分索引解析，top-k 阶段采用 2D 抽取减少重复扫描。

### 实测结果

官方 10/10 用例通过 Verify 全输出检查。历史优化中 2D top-k 与 pair importance 累计降低了耗时；本地开发口径均值为 MBU 3.905%、MFU 1.372%，尚未按仓库协议采集。

### 局限与回退

长上下文用例耗时仍高，距离 90% 目标较大；4-token top-k 批处理在编译器 pass 失败，未合并；不稳定的参数配置保留原实现。

### 下一步

按仓库协议采集中长上下文代表用例并升级 S3，继续拆分两阶段耗时。
