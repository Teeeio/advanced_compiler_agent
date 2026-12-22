# Ascend 910B2C 单卡候选复验

PR #15 · 提交 0ed7768ed0c7dd7704d22289f5909accaf024a7d

本批收到 140 条回执，有效 140 例，失败 0 例。保留候选 35 例，保留基线 105 例。已核对 140 条测量事实。跨形状策略按证据集合去重后共 0 条。

本批 TileLang 10 例、混合实现 34 例、框架对照 96 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| SSDStatePassingFwdOp | 6 / 6 | 6 | 3 | 3 | 0 |
| SSDRecurrentFwdOp | 4 / 4 | 4 | 2 | 2 | 0 |
| FusedTopKFwdOp | 16 / 16 | 16 | 3 | 13 | 0 |
| MergeAttentionStatesFwdOp | 5 / 5 | 5 | 0 | 5 | 0 |
| HadamardTransformFwdOp | 7 / 7 | 7 | 0 | 7 | 0 |
| Conv2dFwdOp | 31 / 31 | 31 | 0 | 31 | 0 |
| MHCPreFwdOp | 3 / 3 | 3 | 0 | 3 | 0 |
| CausalConv1dFwdOp | 5 / 5 | 5 | 3 | 2 | 0 |
| EngramGateConvFwdOp | 3 / 3 | 3 | 0 | 3 | 0 |
| DeltaNetRecurrentFwdOp | 8 / 8 | 8 | 8 | 0 | 0 |
| GLARecurrentFwdOp | 8 / 8 | 8 | 6 | 2 | 0 |
| GDNFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |
| GQADenseFwdOp | 28 / 28 | 28 | 0 | 28 | 0 |
| GQADenseWithLSEFwdOp | 6 / 6 | 6 | 6 | 0 | 0 |
| SSDChunkStateFwdOp | 6 / 6 | 6 | 4 | 2 | 0 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。
因果卷积按四个批次处理打包序列。Conv2d 按原用例名和独立后缀派生两轮种子。

## 已发布策略

本批无。

## 代表用例采集

采集成功 15/15 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| SSDStatePassingFwdOp | 1p3b-init-fp16 | 1 / 20.242 / 20.242 | 1 / 13.301 / 13.301 |
| SSDRecurrentFwdOp | mamba2-1p3b-bfloat16 | 2 / 68.727 / 56.105 | 2 / 61.146 / 54.145 |
| FusedTopKFwdOp | kimi-k2-t512-bias-bfloat16 | 11 / 87.169 / 20.082 | 11 / 83.149 / 19.982 |
| MergeAttentionStatesFwdOp | qwen3-235b-dcp-bfloat16 | 25 / 205.441 / 28.403 | 20 / 301.350 / 163.897 |
| HadamardTransformFwdOp | llama-8b-decode-bfloat16 | 6 / 34.523 / 10.541 | 5 / 37.744 / 13.142 |
| Conv2dFwdOp | resnet-3x3-bias-bfloat16 | 6 / 38.484 / 9.481 | 10 / 119.233 / 19.982 |
| MHCPreFwdOp | hidden-1920 | 29 / 93.691 / 22.082 | 31 / 96.089 / 21.142 |
| CausalConv1dFwdOp | mamba2-2.7b-prefill-4k-bf16 | 96 / 1262.487 / 36.883 | 84 / 1530.033 / 59.046 |
| EngramGateConvFwdOp | train-s96-bfloat16 | 49 / 352.934 / 29.423 | 46 / 340.175 / 16.402 |
| DeltaNetRecurrentFwdOp | serving-b1-h32-bfloat16 | 15 / 86.351 / 10.121 | 13 / 58.326 / 9.220 |
| GLARecurrentFwdOp | serving-b1-h32 | 14 / 67.825 / 10.021 | 13 / 53.005 / 8.981 |
| GDNFwdOp | q35-gva-decode-b1-float16 | 18 / 88.470 / 12.342 | 20 / 114.871 / 13.022 |
| GQADenseFwdOp | qwen3-30b-1k-float16 | 10 / 83.810 / 17.721 | 14 / 112.093 / 17.542 |
| GQADenseWithLSEFwdOp | llama-8b-short-bf16 | 44 / 1426.542 / 108.891 | 42 / 1345.955 / 107.091 |
| SSDChunkStateFwdOp | mamba2-780m-float16-float32 | 10 / 197.159 / 48.705 | 6 / 150.455 / 48.985 |
