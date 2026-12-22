# Ascend 910B2C 单卡候选复验

PR #29 · 提交 bdbab5ab01dcba09e825edaf6f8b2edb934a2fee

本批收到 105 条回执，有效 105 例，失败 0 例。保留候选 50 例，保留基线 55 例。已核对 105 条测量事实。跨形状策略按证据集合去重后共 0 条。

本批 TileLang 50 例、混合实现 55 例、框架对照 0 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| AddFwdOp | 12 / 12 | 12 | 9 | 3 | 0 |
| AmaxFwdOp | 5 / 5 | 5 | 2 | 3 | 0 |
| RMSNormFwdOp | 16 / 16 | 16 | 15 | 1 | 0 |
| MinPMaskFwdOp | 8 / 8 | 8 | 0 | 8 | 0 |
| SSDChunkCumsumFwdOp | 5 / 5 | 5 | 3 | 2 | 0 |
| HadamardTransformFwdOp | 7 / 7 | 7 | 0 | 7 | 0 |
| MergeAttentionStatesFwdOp | 5 / 5 | 5 | 0 | 5 | 0 |
| SSDRecurrentFwdOp | 4 / 4 | 4 | 2 | 2 | 0 |
| MHCPostFwdOp | 2 / 2 | 2 | 0 | 2 | 0 |
| SSDStatePassingFwdOp | 6 / 6 | 6 | 2 | 4 | 0 |
| MLAKVCacheWriteFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |
| FusedTopKFwdOp | 16 / 16 | 16 | 4 | 12 | 0 |
| SSDChunkStateFwdOp | 6 / 6 | 6 | 4 | 2 | 0 |
| TopPMaskFwdOp | 9 / 9 | 9 | 9 | 0 | 0 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。
复测还要求计时后用种子 389 重新校验两版的输出和输入完整性，并核对执行器摘要。复测仅发布实测记录，不能独立形成跨形状策略。

## 已发布策略

本批无。

## 代表用例采集

采集成功 15/15 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| AddFwdOp | hidden-state-prefill-fp32 | 1 / 88.509 / 88.509 | 1 / 46.684 / 46.684 |
| AddFwdOp | cnn-feat-broadcast-fp32 | 1 / 348.895 / 348.895 | 1 / 175.537 / 175.537 |
| AmaxFwdOp | hidden-state-bfloat16 | 1 / 26.903 / 26.903 | 1 / 19.582 / 19.582 |
| RMSNormFwdOp | llama-8b-prefill-bfloat16 | 1 / 308.991 / 308.991 | 1 / 172.917 / 172.917 |
| MinPMaskFwdOp | llama-8b-b64-bfloat16 | 7 / 117.850 / 38.624 | 7 / 244.185 / 153.976 |
| SSDChunkCumsumFwdOp | mamba2-780m-float16 | 3 / 208.481 / 140.374 | 3 / 242.664 / 166.576 |
| HadamardTransformFwdOp | llama-8b-decode-bfloat16 | 6 / 37.345 / 11.501 | 5 / 38.423 / 12.982 |
| MergeAttentionStatesFwdOp | qwen3-235b-dcp-bfloat16 | 25 / 199.559 / 32.664 | 20 / 292.991 / 161.636 |
| SSDRecurrentFwdOp | mamba2-1p3b-bfloat16 | 2 / 68.026 / 55.825 | 2 / 61.186 / 54.246 |
| MHCPostFwdOp | hidden-1920 | 1 / 3.681 / 3.681 | 1 / 2.360 / 2.360 |
| SSDStatePassingFwdOp | 1p3b-init-fp16 | 1 / 20.362 / 20.362 | 1 / 13.361 / 13.361 |
| MLAKVCacheWriteFwdOp | ds-v3-prefill-bfloat16-bfloat16 | 8 / 885.548 / 497.050 | 8 / 1546.175 / 697.250 |
| FusedTopKFwdOp | kimi-k2-t512-bias-bfloat16 | 11 / 82.569 / 20.222 | 11 / 81.390 / 18.922 |
| SSDChunkStateFwdOp | mamba2-780m-float16-float32 | 10 / 188.339 / 48.005 | 6 / 151.234 / 48.245 |
| TopPMaskFwdOp | llama-8b-b1-fp32 | 8121 / 10395.193 / 198.960 | 107 / 1271.366 / 247.045 |
