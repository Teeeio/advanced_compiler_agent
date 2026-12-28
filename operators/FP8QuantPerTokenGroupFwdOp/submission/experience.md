# FP8QuantPerTokenGroupFwdOp · 迁移经验

## 优化原理

每个 token 分组算绝对最大值和缩放系数，融合 FP8 转换及写回。小张量计时容易受启动开销影响。

## 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/FP8QuantPerTokenGroupFwdOp/perf/perf_records.jsonl)，旧版 5 条记录的 MBU 均值为 22.4691%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `kv-index-4k-float32` | 5.5830 | 29.5296 | 同名待核 |
| `kv-index-8k-bfloat16` | 4.5500 | 22.0554 | 同名待核 |
| `kv-index-8k-float16` | 4.5170 | 22.2165 | 同名待核 |
| `kv-index-context-chunk-bfloat16` | 4.0670 | 18.3172 | 同名待核 |
| `kv-index-context-chunk-float16` | 3.6830 | 20.2270 | 同名待核 |

## 局限与回退

提交名与运行名不同。历史调优笔记不能证明所有数据类型均走同一优化分支。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

## 下一步

按 FP8QuantFwdOp 的种子验证量化输出和缩放系数，核对 BF16 与 FP16 分支。
