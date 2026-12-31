# TopPMaskFwdOp

[项目进度](../README.md) · [提交材料 cf5436e2](https://github.com/Teeeio/advanced_compiler_agent/tree/cf5436e2c39a04a0d827faa0d758a6d404082a30/operators/TopPMaskFwdOp/submission) · 2026-12-30

[![TopPMaskFwdOp · MBU 与用例覆盖](../versions/TopPMaskFwdOp/cf5436e2c39a04a0d827faa0d758a6d404082a30.svg)](../versions/TopPMaskFwdOp/cf5436e2c39a04a0d827faa0d758a6d404082a30.svg)

**自动摘录**　本轮　切换到 OpenTileIR 候选（S1）：单 Triton kernel 每 program 处理一行… · 下一步　按官方 runner 对 9 例做 verify 与 3/15/1GiB 计时并补齐…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 guoyihua · OpenTileIR

**本轮未实测**　共 9 例待验证，尚无正确性或性能结论。

**下一步**　按官方 runner 对 9 例做 verify 与 3/15/1GiB 计时并补齐 environment.json/results.jsonl；后续减少 BITS 次整行扫描，重点测 llama-8b-b256-bfloat16 与 qwen3-235b-b128-bfloat16。

**提交说明**　切换到 OpenTileIR 候选（S1）：单 Triton kernel 每 program 处理一行，保序位键整数二分阈值搜索 + dtype 标量解码，rawless 单次 logits 加载。本地开发阶段 9 例 verify 通过，Stage 4 相对基线约 -25% 到 -32%；尚未按新仓官方 3/15/1GiB runner 重采样本。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 2 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deepseek-v3-b17-bfloat16` | logits 17×129280 bfloat16 · masked_logits 17×129280 bfloat16 · p 17 float32 | — | 未提交 | — | — | — |
| `llama2-7b-b100-float16` | logits 100×32000 float16 · masked_logits 100×32000 float16 · p 100 float32 | — | 未提交 | — | — | — |

### GPT-OSS-120B · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-b64-bfloat16` | logits 64×201088 bfloat16 · masked_logits 64×201088 bfloat16 · p 64 float32 | — | 未提交 | — | — | — |

### Llama 8B · 共 5 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1-bfloat16` | logits 1×128256 bfloat16 · masked_logits 1×128256 bfloat16 · p 1 float32 | — | 未提交 | — | — | — |
| `llama-8b-b1-float32` | logits 1×128256 float32 · masked_logits 1×128256 float32 · p 1 float32 | — | 未提交 | — | — | — |
| `llama-8b-b256-bfloat16` | logits 256×128256 bfloat16 · masked_logits 256×128256 bfloat16 · p 256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b256-float16` | logits 256×128256 float16 · masked_logits 256×128256 float16 · p 256 float32 | — | 未提交 | — | — | — |
| `llama-8b-b64-bfloat16` | logits 64×128256 bfloat16 · masked_logits 64×128256 bfloat16 · p 64 float32 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128-bfloat16` | logits 128×151936 bfloat16 · masked_logits 128×151936 bfloat16 · p 128 float32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

TopPMaskFwdOp 对每行 logits 计算 float32 softmax 概率并保留累计质量达到 p 的 token，边界等概率组同组保留。OpenTileIR 实现把浮点排序问题转成保序整数键上的单 program 二分阈值搜索，并处理 NaN、±inf、全 -inf、p=0、p=1 等特殊行；Stage 4 改为只加载一次 logits、用 dtype 转 fp32 与标量解码阈值比较，避免每遍同时加载 raw 位与 logits，并保留原始位模式写回。

### 实测结果

本地开发验证 9/9 PASS（官方 verify 函数，1/1 输出检查，max_abs_err=0）。本地 Stage 4 final 相对初版：deepseek-v3-b17-bfloat16 380.476→261.286 µs，llama-8b-b1-bfloat16 376.042→260.052 µs，llama-8b-b256-bfloat16 1899.360→1325.288 µs，llama-8b-b64-bfloat16 765.234→523.253 µs，gpt-oss-120b-b64-bfloat16 1194.603→850.801 µs，qwen3-235b-b128-bfloat16 1358.204→925.022 µs；其余两例同样约 -25% 到 -32%。上述为 msopprof 5 次最小值开发口径，未按新仓 3/15/1GiB 协议复测。

### 局限与回退

每行仍需多遍整行扫描（位宽二分），平均 MBU 仍低，距离 90% 目标远；CHUNK=16384 存在 UB 超限风险，最终保留 CHUNK=4096；向量 int32→fp32 bitcast 在当前 OpenTile 工具链不 lower，因此采用字典型标量比较。本地只做共享卡开发测量，未与现有 AscendNPU-IR 22.377% MBU 在新协议下对照。

### 下一步

先用官方 runner 对 9 例 verify 与 3/15/1GiB 采样，重点核对 llama-8b-b256-bfloat16 和 qwen3-235b-b128-bfloat16；后续评估减少二分扫描遍数或在线阈值候选，保留标准为 9 例全过、输出位模式一致且平均耗时下降。
