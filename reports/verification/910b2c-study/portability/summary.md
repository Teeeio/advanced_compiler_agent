# Ascend 910B2C 单卡候选复验

PR #14 · 提交 3df9fcc71f8a47c88720504347f5b8414590cabd

本批收到 80 条回执，有效 74 例，失败 6 例。保留候选 27 例，保留基线 47 例。已核对 74 条测量事实。跨形状策略按证据集合去重后共 0 条。

本批 TileLang 24 例、混合实现 4 例、框架对照 52 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| RMSNormFwdOp | 16 / 16 | 16 | 15 | 1 | 0 |
| MHCPostFwdOp | 2 / 2 | 2 | 0 | 2 | 0 |
| SSDStatePassingFwdOp | 6 / 6 | 0 | 0 | 0 | 6 |
| MLAKVCacheWriteFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |
| PagedKVCacheGatherFwdOp | 5 / 5 | 5 | 5 | 0 | 0 |
| PagedKVCacheWriteFwdOp | 5 / 5 | 5 | 1 | 4 | 0 |
| MoEPrePermuteFwdOp | 7 / 7 | 7 | 2 | 5 | 0 |
| MoEPermuteAlignFwdOp | 12 / 12 | 12 | 2 | 10 | 0 |
| FusedTopKFwdOp | 17 / 17 | 17 | 0 | 17 | 0 |
| SharedExpertMLPFwdOp | 6 / 6 | 6 | 2 | 4 | 0 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。
共享专家中间维度 18432 的两例按四块做上投影，计入转换和拼接。

## 已发布策略

本批无。

## 代表用例采集

采集成功 9/10 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| RMSNormFwdOp | llama-8b-prefill-bfloat16 | 1 / 309.751 / 309.751 | 1 / 172.298 / 172.298 |
| MHCPostFwdOp | hidden-1920 | 1 / 3.920 / 3.920 | 1 / 2.420 / 2.420 |
| SSDStatePassingFwdOp | 1p3b-init-bf16 | 未采集 | 未采集 |
| MLAKVCacheWriteFwdOp | ds-v3-prefill-bfloat16-bfloat16 | 8 / 890.528 / 502.590 | 8 / 1598.000 / 747.915 |
| PagedKVCacheGatherFwdOp | llama-cp-unaligned-bf16 | 22 / 117.512 / 15.802 | 20 / 100.789 / 13.221 |
| PagedKVCacheWriteFwdOp | llama-8b-prefill-bfloat16 | 10 / 723.372 / 224.162 | 10 / 1367.856 / 409.541 |
| MoEPrePermuteFwdOp | ds-v3-ep8-t100-bfloat16 | 13 / 304.151 / 220.102 | 13 / 221.802 / 149.175 |
| MoEPermuteAlignFwdOp | ds-v3-t512-int32 | 34 / 818.100 / 572.458 | 35 / 869.746 / 547.515 |
| FusedTopKFwdOp | ds-v3-grouped-t64-float16 | 24 / 224.761 / 37.183 | 26 / 232.001 / 36.263 |
| SharedExpertMLPFwdOp | 32x5120x1536-bfloat16 | 10 / 97.409 / 30.523 | 10 / 107.872 / 24.722 |

## 失败明细

| 算子 | 用例 | 错误 | 筛选时排除 |
|---|---|---|---|
| SSDStatePassingFwdOp | flat-fp32 | AssertionError | tl_state_half=AssertionError |
| SSDStatePassingFwdOp | 2p7b-fp16 | AssertionError | tl_state_half=AssertionError |
| SSDStatePassingFwdOp | 1p3b-fp16 | AssertionError | tl_state_half=AssertionError |
| SSDStatePassingFwdOp | 1p3b-bf16 | AssertionError | tl_state_half=AssertionError |
| SSDStatePassingFwdOp | 1p3b-init-fp16 | AssertionError | tl_state_half=AssertionError |
| SSDStatePassingFwdOp | 1p3b-init-bf16 | AssertionError | tl_state_half=AssertionError |
