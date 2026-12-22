# Ascend 910B2C 单卡候选复验

PR #23 · 提交 ab82f96708069bf29ace1e9f2db527a774b082ce

本批收到 66 条回执，有效 66 例，失败 0 例。保留候选 24 例，保留基线 42 例。已核对 66 条测量事实。跨形状策略按证据集合去重后共 0 条。

本批 TileLang 0 例、框架对照 66 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| DSAPagedFwdOp | 3 / 3 | 3 | 3 | 0 | 0 |
| FP8QuantPerTokenGroupFwdOp | 5 / 5 | 5 | 0 | 5 | 0 |
| PagedKVCacheGatherFwdOp | 2 / 2 | 2 | 2 | 0 | 0 |
| PagedKVCacheWriteFwdOp | 2 / 2 | 2 | 0 | 2 | 0 |
| MLAKVCacheWriteFwdOp | 2 / 2 | 2 | 1 | 1 | 0 |
| GQADenseFwdOp | 1 / 1 | 1 | 0 | 1 | 0 |
| GQAVarlenFwdOp | 5 / 5 | 5 | 0 | 5 | 0 |
| GQAPagedFwdOp | 9 / 9 | 9 | 0 | 9 | 0 |
| MLAPagedFwdOp | 1 / 1 | 1 | 0 | 1 | 0 |
| MoEGroupedGemmFP8FwdOp | 14 / 14 | 14 | 0 | 14 | 0 |
| FP8LightningIndexerFwdOp | 15 / 15 | 15 | 11 | 4 | 0 |
| SamplingFromProbsFwdOp | 7 / 7 | 7 | 7 | 0 | 0 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。

## 已发布策略

本批无。

## 代表用例采集

采集成功 12/12 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| DSAPagedFwdOp | ds-v32-tp2-1k | 43 / 3045.926 / 639.204 | 46 / 2678.969 / 623.702 |
| FP8QuantPerTokenGroupFwdOp | kv-index-context-chunk-float16 | 28 / 1102.550 / 421.802 | 30 / 985.401 / 370.818 |
| PagedKVCacheGatherFwdOp | mla-chunk-fp8-fp16 | 24 / 319.532 / 72.467 | 23 / 260.764 / 56.685 |
| PagedKVCacheWriteFwdOp | qwen3-235b-fp8-bfloat16-float8_e4m3fn | 58 / 8029.562 / 1214.182 | 58 / 9028.702 / 1635.684 |
| MLAKVCacheWriteFwdOp | ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32 | 52 / 4832.863 / 1408.801 | 52 / 5043.905 / 1433.023 |
| GQADenseFwdOp | prefill-scaled-float8_e4m3fn | 31 / 413.360 / 36.343 | 35 / 465.345 / 37.223 |
| GQAVarlenFwdOp | llama-8b-fp8-float8_e4m3fn | 143 / 2040.965 / 84.208 | 159 / 2289.487 / 81.708 |
| GQAPagedFwdOp | llama-8b-fp8kv-decode-float16-float8_e4m3fn | 769 / 10554.995 / 54.385 | 897 / 11608.857 / 54.966 |
| MLAPagedFwdOp | kimi-k2-fp8-bfloat16-float8_e4m3fn | 2561 / 49298.335 / 97.490 | 2433 / 49364.193 / 98.170 |
| MoEGroupedGemmFP8FwdOp | qwen3-235b-dec-b64-down | 81 / 2474.788 / 113.091 | 89 / 2823.422 / 113.132 |
| FP8LightningIndexerFwdOp | ds-v32-decode-b1-float8_e4m3fn | 16 / 176.797 / 27.183 | 15 / 132.214 / 27.243 |
| SamplingFromProbsFwdOp | b64 | 374 / 10888.627 / 7110.551 | 402 / 3308.009 / 86.349 |
