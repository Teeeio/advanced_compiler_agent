# MHCPreFwdOp · OpenTileIR 经验

## 优化原理

采用 Triton Python DSL 描述投影与 Sinkhorn 混合路径；针对小 shape 将可融合阶段合并，减少重复 GM 往返与中间缓冲。

## 实测结果

官方三例 `hidden-1280`、`hidden-1920`、`hidden-2560` 全部通过 Verify 全输出检查。历史上用多轮开发口径做过 split-K、分组与参数搜索，当前提交只记录 S2 正确性证据，不把 event_total 结果作为仓库性能成绩。

## 局限与回退

小 shape 的 MBU 受启动开销主导，距 90% 目标较远；没有稳定超过阈值的优化配置，保留当前最终实现。本算子负责人为 guoyihua；旧 AscendNPU-IR 提交保留在 Git 历史中，本次按负责人安排覆盖。

## 下一步

按仓库协议采集官方三例性能并升级 S3；优先分析小 shape 启动与融合边界。
