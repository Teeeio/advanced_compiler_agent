# MLAVarlenBwdOp · OpenTileIR 经验

## 优化原理

采用 Triton 实现 MLA varlen backward 的 dq 与 dkdv 路径，通过 causal skip 跳过不可见块，并用 D buffer 降低反向归约的重复读写。

## 实测结果

官方四例 `ds-v3-8x4k-bfloat16`、`ds-v3-8x4k-float16`、`ds-v3-mixed-bfloat16`、`kimi-k2-4x8k-bfloat16` 通过 Verify 全输出检查。本地开发口径均值 MBU 2.728%、MFU 21.319%，尚未按仓库协议采集。

## 局限与回退

长序列反向耗时仍高，MBU 距 90% 目标远；进一步 tile/num_stages 实验没有稳定收益，保留当前实现。

## 下一步

按仓库协议采集四例并升级 S3，继续分析 dq 与 dkdv 两条 kernel 的耗时占比。
