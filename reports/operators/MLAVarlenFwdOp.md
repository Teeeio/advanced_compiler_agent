# MLAVarlenFwdOp

[项目进度](../README.md) · [提交材料 a1018e8f](https://github.com/Teeeio/advanced_compiler_agent/tree/a1018e8fb14da1843259b688f199fc4db22dd265/operators/MLAVarlenFwdOp/submission) · 2026-12-31

[![MLAVarlenFwdOp · MBU 与用例覆盖](../versions/MLAVarlenFwdOp/a1018e8fb14da1843259b688f199fc4db22dd265.svg)](../versions/MLAVarlenFwdOp/a1018e8fb14da1843259b688f199fc4db22dd265.svg)

**自动摘录**　本轮　OpenTileIR/Triton 迁移实现，官方 4/4 verify 全输出 PASS（本提交为 S2… · 下一步　按仓库协议补测四例并升级 S3；继续评估长序列分块与流水配置

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S2 正确性验证 · 推进中** · 负责人 yihuace · OpenTileIR · 用例版本 `mla-varlen-r2`

**本轮验证**　共 4 例，正确性通过 4 例。

尚无性能实测，无法计算 4 例的平均 MBU。

**下一步**　按仓库协议补测四例并升级 S3；继续评估长序列分块与流水配置。

**提交说明**　OpenTileIR/Triton 迁移实现，官方 4/4 verify 全输出 PASS（本提交为 S2 正确性证据）；本地开发口径平均 MBU 5.072%、MFU 34.167%，未按仓库 3/15/1GiB 协议采集，不宣称达标。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 共 3 例 · 暂无性能实测

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-8x4k-bfloat16` | cu_seqlens 9 int32 · is_causal=True · k_nope 32768×128×128 bfloat16 · k_pe 32768×64 bfloat16 · lse 32768×128 float32 · o 32768×128×128 bfloat16 · q 32768×128×192 bfloat16 · v 32768×128×128 bfloat16 | 0.01562 | 正确性通过 | — | — | — |
| `ds-v3-8x4k-float16` | cu_seqlens 9 int32 · is_causal=True · k_nope 32768×128×128 float16 · k_pe 32768×64 float16 · lse 32768×128 float32 · o 32768×128×128 float16 · q 32768×128×192 float16 · v 32768×128×128 float16 | 0.001953 | 正确性通过 | — | — | — |
| `ds-v3-mixed-bfloat16` | cu_seqlens 7 int32 · is_causal=True · k_nope 32256×128×128 bfloat16 · k_pe 32256×64 bfloat16 · lse 32256×128 float32 · o 32256×128×128 bfloat16 · q 32256×128×192 bfloat16 · v 32256×128×128 bfloat16 | 0.01562 | 正确性通过 | — | — | — |

### Kimi K2 · 共 1 例 · 暂无性能实测

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-4x8k-bfloat16` | cu_seqlens 5 int32 · is_causal=True · k_nope 32768×64×128 bfloat16 · k_pe 32768×64 bfloat16 · lse 32768×64 float32 · o 32768×64×128 bfloat16 · q 32768×64×192 bfloat16 · v 32768×64×128 bfloat16 | 0.01562 | 正确性通过 | — | — | — |

## 提交者的分析与经验

### MLAVarlenFwdOp · OpenTileIR 经验

### 优化原理

采用 Triton 变长 MLA forward kernel，以 tile 方式覆盖 Q block 和 KV block，使用在线 softmax 累积输出与 LSE；针对尾块拆分和 mask 处理减少无效计算。

### 实测结果

官方四例 `ds-v3-8x4k-bfloat16`、`ds-v3-8x4k-float16`、`ds-v3-mixed-bfloat16`、`kimi-k2-4x8k-bfloat16` 通过 Verify 全输出检查。本地开发口径均值 MBU 5.072%、MFU 34.167%，尚未按仓库协议采集。

### 局限与回退

长序列耗时高且 MBU 距 90% 目标远；部分 BM/BN 与 num_stages 配置没有稳定收益，未合并。

### 下一步

按仓库协议采集四例性能并升级 S3，继续评估长序列分块与流水。
