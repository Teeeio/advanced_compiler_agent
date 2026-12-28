# TopKMaskFwdOp

[项目进度](../README.md) · [提交材料 0dd97e16](https://github.com/Teeeio/advanced_compiler_agent/tree/0dd97e16e7748fafdb8f559894fc12d8e537825d/operators/TopKMaskFwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 9 例待验证，尚无正确性或性能结论。

**历史参考**　旧版 9 条记录平均 MBU 40.5625%，不计入本轮成绩。

**下一步**　在独立基座上验证 9 例，再与 TopKTopP 的新版包装器做共存检查。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。旧仓 43376c19，当前清单 9 例均待复验。

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 共 2 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deepseek-v3-b17-mixed-bfloat16` | k 17 int32 · logits 17×129280 bfloat16 · masked_logits 17×129280 bfloat16 | — | 未提交 | — | — | — |
| `gpt2-b17-mixed-float16` | k 17 int32 · logits 17×50257 float16 · masked_logits 17×50257 float16 | — | 未提交 | — | — | — |

### GPT-OSS-120B · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-b64-bfloat16` | k 64 int32 · logits 64×201088 bfloat16 · masked_logits 64×201088 bfloat16 | — | 未提交 | — | — | — |

### Llama 8B · 共 5 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1-bfloat16` | k 1 int32 · logits 1×128256 bfloat16 · masked_logits 1×128256 bfloat16 | — | 未提交 | — | — | — |
| `llama-8b-b1-float32` | k 1 int32 · logits 1×128256 float32 · masked_logits 1×128256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b256-bfloat16` | k 256 int32 · logits 256×128256 bfloat16 · masked_logits 256×128256 bfloat16 | — | 未提交 | — | — | — |
| `llama-8b-b256-float16` | k 256 int32 · logits 256×128256 float16 · masked_logits 256×128256 float16 | — | 未提交 | — | — | — |
| `llama-8b-b64-bfloat16` | k 64 int32 · logits 64×128256 bfloat16 · masked_logits 64×128256 bfloat16 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128-bfloat16` | k 128 int32 · logits 128×151936 bfloat16 · masked_logits 128×151936 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### TopKMaskFwdOp · 迁移经验

### 优化原理

先确定 top-k 阈值，再按行向量比较并写回掩码。检查阈值处有重复值时是否保持参考语义。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/TopKMaskFwdOp/perf/perf_records.jsonl)，旧版 9 条记录的 MBU 均值为 40.5625%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `deepseek-v3-b17-mixed-bfloat16` | 16.8600 | 32.5886 | 同名待核 |
| `gpt-oss-120b-b64-bfloat16` | 59.7500 | 53.8481 | 同名待核 |
| `gpt2-b17-mixed-float16` | 8.3290 | 25.6449 | 同名待核 |
| `llama-8b-b1-bfloat16` | 15.0080 | 2.1365 | 同名待核 |
| `llama-8b-b1-float32` | 48.2510 | 1.3291 | 同名待核 |
| `llama-8b-b256-bfloat16` | 120.4050 | 68.1736 | 同名待核 |
| `llama-8b-b256-float16` | 120.4490 | 68.1487 | 同名待核 |
| `llama-8b-b64-bfloat16` | 40.3000 | 50.9209 | 同名待核 |
| `qwen3-235b-b128-bfloat16` | 78.0770 | 62.2717 | 同名待核 |

### 局限与回退

与 TopKTopP 共享包装器，必须按算子名和用例 ID 匹配记录。不能在同一工作副本内回写旧包装器。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

在独立基座上验证 9 例，再与 TopKTopP 的新版包装器做共存检查。
