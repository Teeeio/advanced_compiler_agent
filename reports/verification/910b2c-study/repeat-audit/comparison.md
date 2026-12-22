# 910B2C 复测选型对照

PR #29 · 提交 bdbab5ab01dcba09e825edaf6f8b2edb934a2fee

[逐例对照](comparison.csv)按算子、用例、设备型号、协议、模块、源码摘要和调用次数匹配此前最近一次验证通过的任务。两次各自计算基线和候选耗时中位数（µs）。wins 是 6 对中候选严格更快的对数。初筛中位数和 6 对耗时均下降才保留候选。

本次验证通过的任务在计时后还通过种子 389 的数值和输入检查，执行器摘要与任务一致。早期任务可能缺少执行器摘要。两次选型一致仅说明本次比较可复现，不代表 950PR 验收通过。

| 实现 | 算子 | 用例 | 两次保留同一候选 | 两次保留基线 | 选型改变 | 复测失败 | 无可比记录 |
|---|---|---:|---:|---:|---:|---:|---:|
| 合计 | 全部 | 105 | 46 | 54 | 5 | 0 | 0 |
| TileLang 混合 | 全部 | 55 | 16 | 38 | 1 | 0 | 0 |
| TileLang 混合 | FusedTopKFwdOp | 16 | 3 | 12 | 1 | 0 | 0 |
| TileLang 混合 | HadamardTransformFwdOp | 7 | 0 | 7 | 0 | 0 | 0 |
| TileLang 混合 | MLAKVCacheWriteFwdOp | 4 | 0 | 4 | 0 | 0 | 0 |
| TileLang 混合 | MergeAttentionStatesFwdOp | 5 | 0 | 5 | 0 | 0 | 0 |
| TileLang 混合 | MinPMaskFwdOp | 8 | 0 | 8 | 0 | 0 | 0 |
| TileLang 混合 | SSDChunkStateFwdOp | 6 | 4 | 2 | 0 | 0 | 0 |
| TileLang 混合 | TopPMaskFwdOp | 9 | 9 | 0 | 0 | 0 | 0 |
| 纯 TileLang | 全部 | 50 | 30 | 16 | 4 | 0 | 0 |
| 纯 TileLang | AddFwdOp | 12 | 7 | 3 | 2 | 0 | 0 |
| 纯 TileLang | AmaxFwdOp | 5 | 1 | 3 | 1 | 0 | 0 |
| 纯 TileLang | MHCPostFwdOp | 2 | 0 | 2 | 0 | 0 | 0 |
| 纯 TileLang | RMSNormFwdOp | 16 | 15 | 1 | 0 | 0 | 0 |
| 纯 TileLang | SSDChunkCumsumFwdOp | 5 | 3 | 2 | 0 | 0 | 0 |
| 纯 TileLang | SSDRecurrentFwdOp | 4 | 2 | 2 | 0 | 0 | 0 |
| 纯 TileLang | SSDStatePassingFwdOp | 6 | 2 | 3 | 1 | 0 | 0 |
