# DeltaNetFwdOp · 迁移经验

## 优化原理

将扫描状态保留在 UB 中，减少对全局内存的反复读写。解码与分块预填充分别调度，检查末状态。

## 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/DeltaNetFwdOp/perf/perf_records.jsonl)，旧版 18 条记录的 MBU 均值为 36.8644%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `decode-continued-bfloat16` | 23.3060 | 90.6864 | 同名待核 |
| `decode-continued-float16` | 22.6990 | 93.1142 | 同名待核 |
| `decode-fresh-bfloat16` | 11.3870 | 93.5248 | 同名待核 |
| `decode-l2norm-bfloat16` | 7.1230 | 74.1853 | 同名待核 |
| `decode-narrow-b17-bfloat16` | 4.8770 | 43.5030 | 同名待核 |
| `deltanet-1.3b-cont-b4-bfloat16` | 87.2400 | 18.0997 | 同名待核 |
| `deltanet-1.3b-continue-bfloat16` | 29.1220 | 13.5552 | 同名待核 |
| `deltanet-1.3b-decode-b32-bfloat16` | 44.9300 | 94.0835 | 同名待核 |
| `prefill-12k-continued-bfloat16` | 272.1030 | 11.6662 | 同名待核 |
| `prefill-16k-bfloat16` | 359.7600 | 11.7269 | 同名待核 |
| `prefill-2k-bfloat16` | 53.5200 | 9.9874 | 同名待核 |
| `prefill-3000-bfloat16` | 73.7440 | 10.5661 | 同名待核 |
| `prefill-4k-bfloat16` | 195.2800 | 21.8560 | 同名待核 |
| `prefill-8k-bfloat16` | 184.5190 | 11.4543 | 同名待核 |
| `prefill-l2norm-4k-bfloat16` | 234.9250 | 18.1676 | 同名待核 |
| `prefill-l2norm-ragged-bfloat16` | 73.1220 | 8.2442 | 同名待核 |
| `varlen-4x1k-bfloat16` | 41.8280 | 12.9752 | 同名待核 |
| `varlen-ragged-bfloat16` | 180.6710 | 26.1624 | 同名待核 |

## 局限与回退

旧记录写的是入口 deltanet_fwd.py，所记摘要实际对应 _deltanet_chunked.py。第 4 轮和早期汇总分开保留。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

## 下一步

确认入口真正调用分块内核，分别核对解码、预填充及末状态，按 18 个用例复测。
