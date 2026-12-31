# EngramDecodeFwdOp · OpenTileIR 经验

## 优化原理

使用单个融合 Triton kernel 完成投影、门控、膨胀卷积与 SiLU，减少多次 launch 和中间缓冲；对 B4/B8 使用 batched 路径，B1 走单行路径。

## 实测结果

官方三例 `serving-b1-float16`、`serving-b4-float16`、`serving-b8-bfloat16` 通过 Verify 全输出检查。历史轮次在共享卡上做过融合与参数搜索，但未以仓库 3/15/1GiB 协议复测；本次仅提交 S2。

## 局限与回退

开发口径平均 MBU 约 1.0%，小 batch 受启动开销影响明显；未稳定超阈值的候选未合并，保留当前最终实现。

## 下一步

先按仓库协议完成三例性能采集并升级 S3，再针对小 batch 评估融合和分块。
