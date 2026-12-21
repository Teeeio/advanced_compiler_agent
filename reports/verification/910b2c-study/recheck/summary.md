# Ascend 910B2C 单卡候选复验

PR #8 · 提交 93702f6aa32c02cd058011e3b3991803129085ec

本批收到 12 条回执，有效 3 例，失败 9 例。保留候选 3 例，保留基线 0 例。已核对 3 条测量事实。跨形状策略按证据集合去重后共 1 条。

本批 TileLang 3 例、框架对照 9 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| AddFwdOp | 3 / 3 | 3 | 3 | 0 | 0 |
| TopPMaskFwdOp | 9 / 9 | 0 | 0 | 0 | 9 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。

## 已发布策略

- 仅限 910B2C、bfloat16、等形连续 Add 已测形状。相对 tl_fp32_2048，可优先复测 tl_fp32_4096。（2 例）

## 代表用例采集

采集成功 1/2 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| AddFwdOp | hidden-state-prefill-bf16 | 1 / 219.948 / 219.948 | 1 / 88.664 / 88.664 |
| TopPMaskFwdOp | llama-8b-b1-bf16 | 未采集 | 未采集 |

## 失败明细

| 算子 | 用例 | 错误 | 筛选时排除 |
|---|---|---|---|
| TopPMaskFwdOp | llama-8b-b1-bf16 | AssertionError | torch_endpoint_amin=AssertionError |
| TopPMaskFwdOp | llama-8b-b1-fp32 | AssertionError | torch_endpoint_amin=AssertionError |
| TopPMaskFwdOp | llama-8b-b64-bf16 | AssertionError | torch_endpoint_amin=AssertionError |
| TopPMaskFwdOp | llama-8b-b256-fp16 | AssertionError | torch_endpoint_amin=AssertionError |
| TopPMaskFwdOp | llama-8b-b256-bf16 | AssertionError | torch_endpoint_amin=AssertionError |
| TopPMaskFwdOp | qwen3-235b-b128-bf16 | AssertionError | torch_endpoint_amin=AssertionError |
| TopPMaskFwdOp | gpt-oss-120b-b64-bf16 | AssertionError | torch_endpoint_amin=AssertionError |
| TopPMaskFwdOp | deepseek-v3-b17-bf16 | AssertionError | torch_endpoint_amin=AssertionError |
| TopPMaskFwdOp | llama2-7b-b100-fp16 | AssertionError | torch_endpoint_amin=AssertionError |
