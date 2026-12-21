# Ascend 910B2C 单卡候选复验

PR #7 · 提交 ae7909ce456425c236d510e686c0a0c4a18f93be

本批收到 68 条回执，有效 56 例，失败 12 例。保留候选 40 例，保留基线 16 例。已核对 56 条测量事实。跨形状策略按证据集合去重后共 4 条。

本批 TileLang 9 例、框架对照 59 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| AddFwdOp | 12 / 12 | 9 | 5 | 4 | 3 |
| AmaxFwdOp | 5 / 5 | 5 | 0 | 5 | 0 |
| RMSNormFwdOp | 34 / 34 | 34 | 34 | 0 | 0 |
| MinPMaskFwdOp | 8 / 8 | 8 | 1 | 7 | 0 |
| TopPMaskFwdOp | 9 / 9 | 0 | 0 | 0 | 9 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。
超大 RMSNorm 分 4 块并计入拷贝。

## 已发布策略

- 仅限 910B2C、float16、等形连续 Add 已测形状。相对 tl_ub2048，可优先复测 tl_ub4096。（2 例）
- 仅限 910B2C、float32、等形连续 Add 已测形状。相对 tl_ub2048，可优先复测 tl_ub4096。（2 例）
- 仅限 910B2C、float16、预填充 RMSNorm 框架对照 已测形状。相对 torch_eager，可优先复测 npu_rms_norm。（3 例）
- 仅限 910B2C、bfloat16、预填充 RMSNorm 框架对照 已测形状。相对 torch_eager，可优先复测 npu_rms_norm。（4 例）

## 代表用例采集

采集成功 4/5 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| AddFwdOp | hidden-state-prefill-fp32 | 1 / 174.827 / 174.827 | 1 / 89.983 / 89.983 |
| AmaxFwdOp | long-seq-bfloat16 | 1 / 8.821 / 8.821 | 2 / 14.660 / 13.540 |
| RMSNormFwdOp | llama-8b-decode-bfloat16 | 9 / 23.860 / 7.720 | 1 / 2.960 / 2.960 |
| MinPMaskFwdOp | llama-8b-b64-bfloat16 | 7 / 123.006 / 38.101 | 7 / 147.647 / 77.384 |
| TopPMaskFwdOp | llama-8b-b1-bf16 | 未采集 | 未采集 |

## 失败明细

| 算子 | 用例 | 错误 | 筛选时排除 |
|---|---|---|---|
| AddFwdOp | hidden-state-prefill-bf16 | RuntimeError | tl_ub2048=RuntimeError |
| AddFwdOp | llama-7b-ffn-bf16 | RuntimeError | tl_ub2048=RuntimeError |
| AddFwdOp | linear-bias-bf16 | RuntimeError | tl_ub2048=RuntimeError |
| TopPMaskFwdOp | llama-8b-b1-bf16 | AssertionError | torch_sort_amin=AssertionError |
| TopPMaskFwdOp | llama-8b-b1-fp32 | AssertionError | torch_sort_amin=AssertionError |
| TopPMaskFwdOp | llama-8b-b64-bf16 | AssertionError | torch_sort_amin=AssertionError |
| TopPMaskFwdOp | llama-8b-b256-fp16 | AssertionError | torch_sort_amin=AssertionError |
| TopPMaskFwdOp | llama-8b-b256-bf16 | AssertionError | torch_sort_amin=AssertionError |
| TopPMaskFwdOp | qwen3-235b-b128-bf16 | AssertionError | torch_sort_amin=AssertionError |
| TopPMaskFwdOp | gpt-oss-120b-b64-bf16 | AssertionError | torch_sort_amin=AssertionError |
| TopPMaskFwdOp | deepseek-v3-b17-bf16 | AssertionError | torch_sort_amin=AssertionError |
| TopPMaskFwdOp | llama2-7b-b100-fp16 | AssertionError | torch_sort_amin=AssertionError |
