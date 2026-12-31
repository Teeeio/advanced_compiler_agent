# GDNFwdOp · OpenTileIR 经验

## 优化原理

采用 Triton 实现 GDN forward recurrence，并对 state 做 transpose/v-first 分派优化；decode 路径使用较小 tile，prefill/varlen 路径使用状态转置布局以改善连续访问。

## 实测结果

官方 decode 26 例通过 Verify 全输出检查；`prefill-3000-bfloat16`、`prefill-raw-4k-bfloat16`、`prefill-v-first-4k-bfloat16`、`prefill-continued-bfloat16`、`prefill-4k-float16`、`varlen-4x1k-bfloat16`、`varlen-ragged-grouped-float16`、`varlen-v-first-ragged-float16` 通过 CPU 替代参考观察，但受官方参考 FP64 在 NPU 上的限制，不冒充官方 Verify。本地开发口径 34 例均值为 MBU 31.485%、MFU 0.256%。

## 局限与回退

当前只覆盖 26 例官方 Verify 与 8 例 CPU 参考，剩余 244 例未测；整体 MFU 距 80% 目标很远，且部分低层结构无法直接表达。

## 下一步

补齐 CPU 或替代参考批量验证并安排预算，按仓库协议采集代表用例后升级 S3。
