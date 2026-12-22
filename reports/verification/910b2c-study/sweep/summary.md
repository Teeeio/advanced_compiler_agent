# Ascend 910B2C 单卡候选复验

PR #10 · 提交 3ab8298ef23fdaab79385548195f147149f2da01

本批收到 44 条回执，有效 44 例，失败 0 例。保留候选 27 例，保留基线 17 例。已核对 44 条测量事实。跨形状策略按证据集合去重后共 0 条。

本批 TileLang 9 例、框架对照 35 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| SSDChunkCumsumFwdOp | 5 / 5 | 5 | 1 | 4 | 0 |
| HadamardTransformFwdOp | 7 / 7 | 7 | 7 | 0 | 0 |
| TopKMaskFwdOp | 9 / 9 | 9 | 9 | 0 | 0 |
| MergeAttentionStatesFwdOp | 5 / 5 | 5 | 4 | 1 | 0 |
| AddFwdOp | 9 / 9 | 9 | 6 | 3 | 0 |
| TopPMaskFwdOp | 9 / 9 | 9 | 0 | 9 | 0 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。

## 已发布策略

本批无。

## 代表用例采集

采集成功 7/7 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| SSDChunkCumsumFwdOp | mamba2-780m-float16 | 8 / 133.324 / 53.742 | 7 / 151.786 / 74.723 |
| HadamardTransformFwdOp | llama-8b-decode-bfloat16 | 87 / 419.217 / 12.761 | 6 / 36.041 / 11.361 |
| TopKMaskFwdOp | llama-8b-b1-bfloat16 | 13 / 220.969 / 180.267 | 13 / 47.262 / 15.541 |
| MergeAttentionStatesFwdOp | qwen3-235b-dcp-bfloat16 | 25 / 194.849 / 27.081 | 25 / 202.209 / 28.081 |
| AddFwdOp | hidden-state-prefill-fp32 | 1 / 88.763 / 88.763 | 1 / 45.242 / 45.242 |
| AddFwdOp | cnn-feat-broadcast-fp32 | 1 / 347.294 / 347.294 | 1 / 179.467 / 179.467 |
| TopPMaskFwdOp | llama-8b-b1-fp32 | 8114 / 10356.990 / 197.708 | 8121 / 10387.488 / 199.968 |
