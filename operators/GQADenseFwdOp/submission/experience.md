# GQADenseFwdOp · 迁移经验

## 优化原理

解码阶段按键序列分块，分别计算局部结果并用 LSE 合并。短解码与长预填充要分开看，避免只优化总耗时。

## 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/GQADenseFwdOp/perf/perf_records.jsonl)，旧版 29 条记录的 MBU 均值为 63.8962%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `falcon-7b-2k-bfloat16` | 31.5160 | 34.4247 | 同名待核 |
| `gemma-2b-8k-b16-bfloat16` | 98.5060 | 85.2413 | 同名待核 |
| `gemma-2b-8k-b16-float16` | 98.6680 | 85.1017 | 同名待核 |
| `gemma-2b-8k-bs1-bfloat16` | 15.9050 | 32.9962 | 同名待核 |
| `gemma-2b-8k-bs1-float16` | 15.9290 | 32.9472 | 同名待核 |
| `llama-70b-32k-bfloat16` | 354.1880 | 94.7592 | 同名待核 |
| `llama-70b-32k-float16` | 352.4620 | 95.2233 | 同名待核 |
| `llama-70b-4k-bfloat16` | 182.5640 | 92.0770 | 同名待核 |
| `llama-70b-4k-float16` | 181.8950 | 92.4160 | 同名待核 |
| `llama-8b-32k-bfloat16` | 676.4860 | 99.2143 | 同名待核 |
| `llama-8b-32k-float16` | 675.5180 | 99.3564 | 同名待核 |
| `llama-8b-4k-bfloat16` | 358.2740 | 93.7473 | 同名待核 |
| `llama-8b-4k-float16` | 355.3830 | 94.5098 | 同名待核 |
| `llama-8b-softcap-float16` | 357.3480 | 93.9903 | 同名待核 |
| `prefill-rope-bfloat16` | 35.6310 | 5.4604 | 同名待核 |
| `prefill-rope-float16` | 35.3540 | 5.5031 | 同名待核 |
| `prefill-scaled-float8_e4m3fn-float16` | — | — | 缺同名记录 |
| `qwen3-30b-128k-float16` | 178.1540 | 94.1783 | 同名待核 |
| `qwen3-30b-16k-float16` | 29.5040 | 71.1140 | 同名待核 |
| `qwen3-30b-1k-float16` | 8.0770 | 16.3536 | 同名待核 |
| `qwen3-30b-256k-float16` | 346.3940 | 96.8709 | 同名待核 |
| `qwen3-30b-32k-float16` | 50.2800 | 83.4392 | 同名待核 |
| `qwen3-30b-4k-float16` | 13.7590 | 38.1784 | 同名待核 |
| `qwen3-30b-64k-float16` | 92.6050 | 90.5960 | 同名待核 |
| `qwen3-30b-8k-float16` | 18.5270 | 56.6537 | 同名待核 |
| `qwen3-8b-chunked-b8-bfloat16` | 524.8830 | 9.9887 | 同名待核 |
| `qwen3-8b-chunked-prefill-bfloat16` | 75.0440 | 8.7331 | 同名待核 |
| `starcoder-8k-float16` | 58.2590 | 72.4157 | 同名待核 |
| `starcoderbase-3b-8k-bfloat16` | 56.3010 | 74.6985 | 同名待核 |

## 局限与回退

旧版 prefill-scaled-float8_e4m3fn 缺少当前 ID 的输出类型后缀，未自动关联。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

## 下一步

先验证 prefill-scaled-float8_e4m3fn-float16 的输出类型，再测解码与预填充两条路径。
