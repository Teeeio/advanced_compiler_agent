# TopKTopPMaskFwdOp

[项目进度](../README.md) · [提交材料 bf944ba5](https://github.com/Teeeio/advanced_compiler_agent/tree/bf944ba5080d3ff3ddd0100b2fc90375149bb9f0/operators/TopKTopPMaskFwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 8 例待验证，尚无正确性或性能结论。

**历史参考**　第 8 轮平均 MBU 46.1938%，不计入本轮成绩。

**下一步**　先验证单行 BF16、FP32 的拆分分支及其它 6 例的回退路径，重测高波动用例并核对 TopKMask 注册。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。现场第 8 轮，当前清单 8 例均待复验。

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 共 2 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deepseek-v3-b100-bfloat16` | k 100 int32 · logits 100×129280 bfloat16 · masked_logits 100×129280 bfloat16 · p 100 float32 | — | 未提交 | — | — | — |
| `gpt2-b17-mixed-float16` | k 17 int32 · logits 17×50257 float16 · masked_logits 17×50257 float16 · p 17 float32 | — | 未提交 | — | — | — |

### Llama 8B · 共 5 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1-bfloat16` | k 1 int32 · logits 1×128256 bfloat16 · masked_logits 1×128256 bfloat16 · p 1 float32 | — | 未提交 | — | — | — |
| `llama-8b-b1-float32` | k 1 int32 · logits 1×128256 float32 · masked_logits 1×128256 float32 · p 1 float32 | — | 未提交 | — | — | — |
| `llama-8b-b256-bfloat16` | k 256 int32 · logits 256×128256 bfloat16 · masked_logits 256×128256 bfloat16 · p 256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b256-float16` | k 256 int32 · logits 256×128256 float16 · masked_logits 256×128256 float16 · p 256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b64-bfloat16` | k 64 int32 · logits 64×128256 bfloat16 · masked_logits 64×128256 bfloat16 · p 64 float32 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128-bfloat16` | k 128 int32 · logits 128×151936 bfloat16 · masked_logits 128×151936 bfloat16 · p 128 float32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### TopKTopPMaskFwdOp · 迁移经验

### 优化原理

第八轮针对单行输入拆分工作量，将候选分块后按序收集，再写出掩码。其余形状保留常规路径。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/TopKTopPMaskFwdOp/perf/perf_records.jsonl)，旧版 8 条记录的 MBU 均值为 14.0649%。独立保留第8轮原始计时，按其记录字节量与耗时复算历史均值为 46.1938%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表两列 MBU 单位均为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 第 8 轮 MBU | 历史对应情况 |
|---|---:|---:|---:|---|
| `deepseek-v3-b100-bfloat16` | 128.5300 | 25.1463 | 76.5027 | 波动超过 5% |
| `gpt2-b17-mixed-float16` | 56.2550 | 3.7970 | 6.6062 | 同名待核 |
| `llama-8b-b1-bfloat16` | 61.3520 | 0.5226 | 2.4170 | 波动超过 5% |
| `llama-8b-b1-float32` | 202.8670 | 0.3161 | 3.4464 | 同名待核 |
| `llama-8b-b256-bfloat16` | 318.0000 | 25.8129 | 78.2613 | 同名待核 |
| `llama-8b-b256-float16` | 426.8030 | 19.2326 | 76.7754 | 同名待核 |
| `llama-8b-b64-bfloat16` | 125.2470 | 16.3846 | 53.3890 | 波动超过 5% |
| `qwen3-235b-b128-bfloat16` | 228.1840 | 21.3074 | 72.1522 | 同名待核 |

### 局限与回退

固定基座包含早期版本。第八轮使用配套快照和包装器，历史计时有 3 例波动超过 5%。说明中的个人路径已脱敏。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

先验证单行 BF16、FP32 的拆分分支及其它 6 例的回退路径，重测高波动用例并核对 TopKMask 注册。
