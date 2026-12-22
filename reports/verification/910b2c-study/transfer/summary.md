# Ascend 910B2C 单卡候选复验

PR #16 · 提交 611f2f0ff1a8a2151b70c86014801dd6d9ac01e3

本批收到 130 条回执，有效 130 例，失败 0 例。保留候选 46 例，保留基线 84 例。已核对 130 条测量事实。跨形状策略按证据集合去重后共 0 条。

本批 TileLang 5 例、框架对照 125 例。仅供本机筛选，不作为 950PR 正式验收或 GPU 持平证据。

种子 75 筛选、193 复验。NPU Event 以微秒计，预热 3 次，ABBA 三轮，每版 6 个样本取中位数。筛选中位数下降且复验六对均下降才保留候选。其余有效用例保留基线。

| 算子 | 回执 / 计划 | 有效 | 保留候选 | 保留基线 | 失败 |
|---|---:|---:|---:|---:|---:|
| SSDChunkCumsumFwdOp | 5 / 5 | 5 | 3 | 2 | 0 |
| RoPEFwdOp | 7 / 7 | 7 | 0 | 7 | 0 |
| EngramDecodeFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |
| EngramGateConvBwdOp | 3 / 3 | 3 | 0 | 3 | 0 |
| MHADecodePagedWithKVCacheFwdOp | 7 / 7 | 7 | 6 | 1 | 0 |
| MLADecodeWithKVCacheFwdOp | 18 / 18 | 18 | 12 | 6 | 0 |
| FFTC2CFwdOp | 8 / 8 | 8 | 0 | 8 | 0 |
| SSDChunkScanFwdOp | 4 / 4 | 4 | 0 | 4 | 0 |
| Mamba2FwdOp | 8 / 8 | 8 | 0 | 8 | 0 |
| MoEGroupedGemmFwdOp | 9 / 9 | 9 | 0 | 9 | 0 |
| MLAPagedFwdOp | 4 / 4 | 4 | 3 | 1 | 0 |
| GQAPagedFwdOp | 15 / 15 | 15 | 14 | 1 | 0 |
| GLAChunkFwdOp | 8 / 8 | 8 | 8 | 0 | 0 |
| GQADenseBwdOp | 8 / 8 | 8 | 0 | 8 | 0 |
| GQAVarlenFwdOp | 14 / 14 | 14 | 0 | 14 | 0 |
| TopKSelectFwdOp | 3 / 3 | 3 | 0 | 3 | 0 |
| IndexedExpertMLPFwdOp | 2 / 2 | 2 | 0 | 2 | 0 |
| MoEExpertMLPFwdOp | 1 / 1 | 1 | 0 | 1 | 0 |
| FusedMoEExpertsFwdOp | 1 / 1 | 1 | 0 | 1 | 0 |
| FusedMoEFwdOp | 1 / 1 | 1 | 0 | 1 | 0 |

[逐例样本、选择及错误](cases.csv) 中 rank_us 列出筛选阶段每版 3 个样本，speedup 为复验时基线中位数除以候选中位数，calls 为每个样本的调用次数。
分组矩阵乘在专家数不小于 32 时分四块，路由与布局转换均计时。

## 已发布策略

本批无。

## 代表用例采集

采集成功 16/20 例。各列依次为任务数、总时长和最长任务时长（µs）。独立采集，不参与候选选择。总时长不代表设备忙碌并集。

| 算子 | 用例 | 基线 | 候选 |
|---|---|---:|---:|
| SSDChunkCumsumFwdOp | mamba2-780m-float16 | 3 / 208.480 / 140.074 | 3 / 243.684 / 167.537 |
| RoPEFwdOp | llama3-8b-decode-b64-bfloat16 | 30 / 146.394 / 10.021 | 36 / 147.415 / 8.621 |
| EngramDecodeFwdOp | serving-b8-bfloat16 | 52 / 123.171 / 4.860 | 54 / 126.413 / 4.421 |
| EngramGateConvBwdOp | train-s96-bfloat16 #2 | 95 / 709.147 / 18.041 | 89 / 699.293 / 18.562 |
| MHADecodePagedWithKVCacheFwdOp | speculative-decode-fp16 | 24 / 231.166 / 22.943 | 22 / 203.219 / 23.142 |
| MLADecodeWithKVCacheFwdOp | ds-v3-single-request-bfloat16 | 11 / 108.870 / 30.084 | 11 / 108.052 / 28.063 |
| FFTC2CFwdOp | latency-4k-complex64 | 241 / 674.169 / 19.362 | 217 / 856.888 / 19.562 |
| SSDChunkScanFwdOp | 780m-fp16 | 98 / 2229.343 / 106.271 | 25 / 2507.751 / 364.016 |
| Mamba2FwdOp | mamba2-2p7b-bfloat16 | 93 / 2150.755 / 127.473 | 70 / 2443.484 / 304.111 |
| MoEGroupedGemmFwdOp | qwen3-30b-ep8-routed256-bfloat16 | 17 / 477.148 / 192.679 | 18 / 676.068 / 253.945 |
| MLAPagedFwdOp | ds-v3-ragged-bfloat16-bfloat16 | 24 / 361.736 / 50.665 | 23 / 357.136 / 51.425 |
| GQAPagedFwdOp | llama-70b-p64-float16-float16 | 45 / 1573.459 / 188.879 | 41 / 1538.234 / 190.459 |
| GLAChunkFwdOp | 2k-fp16 | 94 / 748.074 / 92.569 | 108 / 731.953 / 90.909 |
| GQADenseBwdOp | llama-8b-short-float16 | 68 / 2508.852 / 130.993 | 72 / 2541.292 / 135.494 |
| GQAVarlenFwdOp | llama-8b-uniform-float16 | 90 / 1562.776 / 63.566 | 106 / 1842.085 / 61.487 |
| TopKSelectFwdOp | ds-v32-topk-decode-b1 | 11 / 43.326 / 13.942 | 11 / 41.223 / 14.222 |
| IndexedExpertMLPFwdOp | qwen3-235b-t32-bfloat16 | 未采集 | 未采集 |
| MoEExpertMLPFwdOp | gpt-oss-20b-prefill-bf16 | 未采集 | 未采集 |
| FusedMoEExpertsFwdOp | gpt-oss-20b-prefill-bfloat16 | 未采集 | 未采集 |
| FusedMoEFwdOp | qwen3-30b-decode-b1-bfloat16 | 未采集 | 未采集 |
