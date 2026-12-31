# MLAVarlenFwdOp · OpenTileIR 经验

## 优化原理

采用 Triton 变长 MLA forward kernel，以 tile 方式覆盖 Q block 和 KV block，使用在线 softmax 累积输出与 LSE；针对尾块拆分和 mask 处理减少无效计算。

## 实测结果

官方四例 `ds-v3-8x4k-bfloat16`、`ds-v3-8x4k-float16`、`ds-v3-mixed-bfloat16`、`kimi-k2-4x8k-bfloat16` 通过 Verify 全输出检查。本地开发口径均值 MBU 5.072%、MFU 34.167%，尚未按仓库协议采集。

## 局限与回退

长序列耗时高且 MBU 距 90% 目标远；部分 BM/BN 与 num_stages 配置没有稳定收益，未合并。

## 下一步

按仓库协议采集四例性能并升级 S3，继续评估长序列分块与流水。
