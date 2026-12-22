# Ascend 910B2C 单卡候选复验

PR #11 · 提交 5e59b44eb32ca66e52f307f1d229a55613e90c4f

本批收到 60 条回执，有效 60 例，失败 0 例。保留候选 45 例，保留基线 15 例。已核对 60 条测量事实。跨形状策略按证据集合去重后共 2 条。

本批 TileLang 5 例、混合实现 9 例、框架对照 46 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| AmaxFwdOp | 5 / 5 | 5 | 1 | 4 | 0 |
| GemmFwdOp | 20 / 20 | 20 | 18 | 2 | 0 |
| CausalConv1dUpdateFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |
| SSDRecurrentFwdOp | 4 / 4 | 4 | 4 | 0 | 0 |
| TopKTopPMaskFwdOp | 8 / 8 | 8 | 8 | 0 | 0 |
| MHCPostFwdOp | 3 / 3 | 3 | 0 | 3 | 0 |
| MoEPostPermuteFwdOp | 7 / 7 | 7 | 5 | 2 | 0 |
| TopPMaskFwdOp | 9 / 9 | 9 | 9 | 0 | 0 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。

## 已发布策略

- 仅限 910B2C、bfloat16、TopP 混合实现的 16 路累加 已测形状。相对 torch_lane_gather，可优先复测 tl_lane_gather。（6 例）
- 仅限 910B2C、float16、TopP 混合实现的 16 路累加 已测形状。相对 torch_lane_gather，可优先复测 tl_lane_gather。（2 例）

## 代表用例采集

采集成功 8/8 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| AmaxFwdOp | hidden-state-bfloat16 | 1 / 26.861 / 26.861 | 1 / 19.321 / 19.321 |
| GemmFwdOp | ds-v3-decode-down-bfloat16 | 2 / 73.803 / 47.582 | 1 / 22.841 / 22.841 |
| CausalConv1dUpdateFwdOp | mamba2-2.7b-decode-b64-bfloat16 | 10 / 125.367 / 45.642 | 23 / 201.368 / 19.161 |
| SSDRecurrentFwdOp | mamba2-1p3b-bfloat16 | 11 / 86.762 / 18.041 | 10 / 58.742 / 11.640 |
| TopKTopPMaskFwdOp | llama-8b-b1-float32 | 27 / 748.788 / 197.128 | 26 / 170.247 / 38.122 |
| MHCPostFwdOp | hidden-1920 | 5 / 13.301 / 6.981 | 5 / 13.560 / 7.040 |
| MoEPostPermuteFwdOp | ds-v3-ep8-t100-bfloat16 | 6 / 86.504 / 26.381 | 5 / 74.543 / 27.001 |
| TopPMaskFwdOp | llama-8b-b1-fp32 | 8121 / 10384.682 / 198.948 | 107 / 1294.830 / 251.171 |
