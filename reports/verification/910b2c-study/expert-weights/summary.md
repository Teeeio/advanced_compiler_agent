# Ascend 910B2C 单卡候选复验

PR #22 · 提交 d37cf0f918be976afc6a8791866f3609d45e5bfb

本批收到 39 条回执，有效 36 例，失败 3 例。保留候选 0 例，保留基线 36 例。已核对 36 条测量事实。跨形状策略按证据集合去重后共 0 条。

本批 TileLang 0 例、框架对照 39 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| FusedMoESharedExpertFwdOp | 16 / 16 | 16 | 0 | 16 | 0 |
| MoEGroupedGemmFwdOp | 5 / 5 | 2 | 0 | 2 | 3 |
| IndexedExpertMLPFwdOp | 6 / 6 | 6 | 0 | 6 | 0 |
| MoEExpertMLPFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |
| FusedMoEExpertsFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |
| FusedMoEFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。

## 已发布策略

本批无。

## 代表用例采集

采集成功 2/2 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| FusedMoESharedExpertFwdOp | qwen3-235b-t512-bfloat16 | 146 / 57110.951 / 1943.154 | 162 / 81036.225 / 2163.836 |
| MoEGroupedGemmFwdOp | ds-v3-decode-swiglu-bfloat16 | 149 / 69624.963 / 2195.939 | 165 / 103642.267 / 2516.751 |

## 失败明细

| 算子 | 用例 | 错误 | 筛选时排除 |
|---|---|---|---|
| MoEGroupedGemmFwdOp | ds-v3-decode-mlp-up-bfloat16 | RuntimeError | — |
| MoEGroupedGemmFwdOp | ds-v3-decode-mlp-up-float16 | RuntimeError | — |
| MoEGroupedGemmFwdOp | ds-v3-prefill-mlp-up-bfloat16 | RuntimeError | — |
