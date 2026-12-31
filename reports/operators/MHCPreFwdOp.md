# MHCPreFwdOp

[项目进度](../README.md) · [提交材料 a531a272](https://github.com/Teeeio/advanced_compiler_agent/tree/a531a2725fea2d97e70be235774acb4838240dbd/operators/MHCPreFwdOp/submission) · 2026-12-31

[![MHCPreFwdOp · MBU 与用例覆盖](../versions/MHCPreFwdOp/a531a2725fea2d97e70be235774acb4838240dbd.svg)](../versions/MHCPreFwdOp/a531a2725fea2d97e70be235774acb4838240dbd.svg)

**自动摘录**　本轮　本次按负责人安排提交 OpenTileIR 快照并覆盖原旧路线快照，旧版本保留在 Git 历史 · 下一步　按仓库 3 预热、15 采样、1 GiB flush 协议补测三例并升级 S3；继续分析小 shape…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S2 正确性验证 · 推进中** · 负责人 guoyihua · OpenTileIR

**本轮验证**　共 3 例，正确性通过 3 例。

尚无性能实测，无法计算 3 例的平均 MBU。

**下一步**　按仓库 3 预热、15 采样、1 GiB flush 协议补测三例并升级 S3；继续分析小 shape 启动开销和投影/混合融合。

**提交说明**　本算子负责人为 guoyihua；本次按负责人安排提交 OpenTileIR 快照并覆盖原旧路线快照，旧版本保留在 Git 历史。OpenTileIR/Triton 迁移实现，官方 3/3 verify 全输出 PASS（本提交为 S2 正确性证据）；本地开发口径平均 MBU 0.597%、MFU 0.004%，未按仓库 3/15/1GiB 协议采集，不宣称达标。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `hidden-1280` | alpha_post=1.0 · alpha_pre=1.0 · alpha_res=1.0 · b 24 float32 · h_post 1×4 float32 · phi 5120×24 float32 · sinkhorn_eps=0.02 · sinkhorn_repeat=1 · x 1×5120 bfloat16 · x_layer 1×1280 bfloat16 · x_res 1×5120 bfloat16 | 4.768e-07 | 正确性通过 | — | — | — |
| `hidden-1920` | alpha_post=1.0 · alpha_pre=1.0 · alpha_res=1.0 · b 24 float32 · h_post 2×4 float32 · phi 7680×24 float32 · sinkhorn_eps=0.02 · sinkhorn_repeat=1 · x 2×7680 bfloat16 · x_layer 2×1920 bfloat16 · x_res 2×7680 bfloat16 | 0.007812 | 正确性通过 | — | — | — |
| `hidden-2560` | alpha_post=1.0 · alpha_pre=1.0 · alpha_res=1.0 · b 24 float32 · h_post 4×4 float32 · phi 10240×24 float32 · sinkhorn_eps=0.02 · sinkhorn_repeat=1 · x 4×10240 bfloat16 · x_layer 4×2560 bfloat16 · x_res 4×10240 bfloat16 | 0.007812 | 正确性通过 | — | — | — |

## 提交者的分析与经验

### MHCPreFwdOp · OpenTileIR 经验

### 优化原理

采用 Triton Python DSL 描述投影与 Sinkhorn 混合路径；针对小 shape 将可融合阶段合并，减少重复 GM 往返与中间缓冲。

### 实测结果

官方三例 `hidden-1280`、`hidden-1920`、`hidden-2560` 全部通过 Verify 全输出检查。历史上用多轮开发口径做过 split-K、分组与参数搜索，当前提交只记录 S2 正确性证据，不把 event_total 结果作为仓库性能成绩。

### 局限与回退

小 shape 的 MBU 受启动开销主导，距 90% 目标较远；没有稳定超过阈值的优化配置，保留当前最终实现。本算子负责人为 guoyihua；旧 AscendNPU-IR 提交保留在 Git 历史中，本次按负责人安排覆盖。

### 下一步

按仓库协议采集官方三例性能并升级 S3；优先分析小 shape 启动与融合边界。
