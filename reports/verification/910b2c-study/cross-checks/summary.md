# Ascend 910B2C 单卡候选复验

PR #17 · 提交 9a74fbbcba1492628e280f5fc7092b18b011d9f7

本批收到 64 条回执，有效 64 例，失败 0 例。保留候选 42 例，保留基线 22 例。已核对 64 条测量事实。跨形状策略按证据集合去重后共 0 条。

本批 TileLang 0 例、框架对照 64 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| KDAFwdOp | 8 / 8 | 8 | 8 | 0 | 0 |
| NSAVarlenFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |
| NSACompressedVarlenFwdOp | 3 / 3 | 3 | 3 | 0 | 0 |
| GQABwdOp | 8 / 8 | 8 | 6 | 2 | 0 |
| SelectiveScanFwdOp | 9 / 9 | 9 | 2 | 7 | 0 |
| NSATopKVarlenFwdOp | 10 / 10 | 10 | 10 | 0 | 0 |
| MLADenseBwdOp | 1 / 1 | 1 | 1 | 0 | 0 |
| GLAChunkBwdOp | 8 / 8 | 8 | 8 | 0 | 0 |
| DeltaNetChunkBwdOp | 9 / 9 | 9 | 0 | 9 | 0 |
| DSADenseFwdOp | 4 / 4 | 4 | 4 | 0 | 0 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。

## 已发布策略

本批无。

## 代表用例采集

采集成功 10/10 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| KDAFwdOp | kda-tp1-decode-b1-bfloat16 | 27 / 146.356 / 13.941 | 25 / 126.673 / 14.121 |
| NSAVarlenFwdOp | prefill-ragged-bfloat16 | 154 / 25178.721 / 3602.040 | 174 / 25394.359 / 3601.621 |
| NSACompressedVarlenFwdOp | prefill-ragged-bfloat16 | 55 / 718.109 / 53.726 | 54 / 696.972 / 54.406 |
| GQABwdOp | llama-70b-short-bfloat16 | 62 / 2402.601 / 141.134 | 66 / 2395.902 / 141.574 |
| SelectiveScanFwdOp | mamba-2.8b-decode-bfloat16 | 20 / 88.167 / 13.662 | 19 / 82.390 / 12.802 |
| NSATopKVarlenFwdOp | prefill-4x1k-float16 | 65 / 936.252 / 88.169 | 57 / 858.006 / 96.710 |
| MLADenseBwdOp | ds-v2-lite-3k-bfloat16 | 901 / 39081.790 / 223.583 | 933 / 38257.126 / 226.243 |
| GLAChunkBwdOp | train-2k-float16 | 321 / 2356.885 / 90.709 | 326 / 2099.610 / 90.809 |
| DeltaNetChunkBwdOp | train-2k-fp16 | 365 / 3286.488 / 91.330 | 370 / 3423.201 / 91.309 |
| DSADenseFwdOp | ds-v32-kv4k-bfloat16 | 65 / 17729.992 / 905.690 | 69 / 3385.639 / 230.423 |
