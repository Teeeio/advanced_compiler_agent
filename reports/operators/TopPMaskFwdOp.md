# TopPMaskFwdOp

[项目进度](../README.md) · [提交材料 16306b5e](https://github.com/Teeeio/advanced_compiler_agent/tree/16306b5e15a68ebd629f3af164f1b92c52399345/operators/TopPMaskFwdOp/submission) · 2026-12-29

[![TopPMaskFwdOp · MBU 与用例覆盖](../versions/TopPMaskFwdOp/16306b5e15a68ebd629f3af164f1b92c52399345.svg)](../versions/TopPMaskFwdOp/16306b5e15a68ebd629f3af164f1b92c52399345.svg)

**自动摘录**　本轮　提交 v13 实现（masks.py、radix_reduce.py） · 下一步　保持 v13 实现并记录多遍全词表扫描与逐位一致门禁瓶颈；后续在减少扫描遍数、权重路径或转…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 guoyihua · AscendNPU-IR

**本轮验证**　共 9 例，正确性通过 9 例。

**平均 MBU 22.377%**，距 90% 目标还差 67.623 个百分点。

已测 9 例中，0 例的 MBU 达到 90%。最低的两例依次为 `llama-8b-b1-bfloat16`（1.921%）、`llama-8b-b1-float32`（3.686%）。

**下一步**　保持 v13 实现并记录多遍全词表扫描与逐位一致门禁瓶颈；后续在减少扫描遍数、权重路径或转 OpenTileIR 上继续探索，等待正式锁频协议复测。

**提交说明**　S3 性能优化（开发口径）：9/9 正确且已测，max_abs_err 均为 0；平均 MBU 22.377%、MFU 0.164%，距 MBU 90% 目标差 67.623 个百分点。提交 v13 实现（masks.py、radix_reduce.py）。

[本路线历史最佳 22.377%](https://github.com/Teeeio/advanced_compiler_agent/commit/16306b5e15a68ebd629f3af164f1b92c52399345)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 2/2 · MBU 20.288%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deepseek-v3-b17-bfloat16` | logits 17×129280 bfloat16 · masked_logits 17×129280 bfloat16 · p 17 float32 | 0 | guoyihua | 32.142 | 17.094% | -72.906 |
| `llama2-7b-b100-float16` | logits 100×32000 float16 · masked_logits 100×32000 float16 · p 100 float32 | 0 | guoyihua | 34.071 | 23.481% | -66.519 |

### GPT-OSS-120B · 性能已测 1/1 · MBU 33.044%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-b64-bfloat16` | logits 64×201088 bfloat16 · masked_logits 64×201088 bfloat16 · p 64 float32 | 0 | guoyihua | 97.367 | 33.044% | -56.956 |

### Llama 8B · 性能已测 5/5 · MBU 19.012%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1-bfloat16` | logits 1×128256 bfloat16 · masked_logits 1×128256 bfloat16 · p 1 float32 | 0 | guoyihua | 16.688 | 1.921% | -88.079 |
| `llama-8b-b1-float32` | logits 1×128256 float32 · masked_logits 1×128256 float32 · p 1 float32 | 0 | guoyihua | 17.399 | 3.686% | -86.314 |
| `llama-8b-b256-bfloat16` | logits 256×128256 bfloat16 · masked_logits 256×128256 bfloat16 · p 256 float32 | 0 | guoyihua | 233.022 | 35.226% | -54.774 |
| `llama-8b-b256-float16` | logits 256×128256 float16 · masked_logits 256×128256 float16 · p 256 float32 | 0 | guoyihua | 295.070 | 27.819% | -62.181 |
| `llama-8b-b64-bfloat16` | logits 64×128256 bfloat16 · masked_logits 64×128256 bfloat16 · p 64 float32 | 0 | guoyihua | 77.703 | 26.410% | -63.590 |

### Qwen3-235B · 性能已测 1/1 · MBU 32.713%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128-bfloat16` | logits 128×151936 bfloat16 · masked_logits 128×151936 bfloat16 · p 128 float32 | 0 | guoyihua | 148.626 | 32.713% | -57.287 |

## 提交者的分析与经验

### 优化原理

TopPMaskFwdOp 是流式 Top-P 采样掩码算子。当前 v13 候选由 `sampling/masks.py` 与 `sampling/radix_reduce.py` 组成，使用基数统计/归约和 SIMD 行块完成阈值搜索与掩码写出；为保持与参考逐位一致，需要多遍扫描词表并做精确权重处理，限制了带宽利用率。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 9 个官方用例：9/9 正确，最大绝对误差均为 0；平均 **MBU 22.377%**（目标 90%，差 67.623 个百分点），MFU 0.164%。代表值：`llama-8b-b1-bfloat16` 16.69 µs / MBU 1.92%，`llama-8b-b256-bfloat16` 233.02 µs / 35.23%，`qwen3-235b-b128-bfloat16` 148.63 µs / 32.71%，`deepseek-v3-b17-bfloat16` 32.14 µs / 17.09%。

### 局限与回退

逐位一致门禁要求多遍全词表扫描，小 batch/短序列用例固定开销也拉低算术平均；本次计时未锁频、宿主机独占未核实。历史轮次未完成 GPU-vs-NPU 持平对比；v13 已是当前基线，未有更高收益候选落地。

### 下一步

等待维护者按 `ascend950-profiler-locked-v1` 复测 9 例。优化上继续评估减少扫描遍数、单遍多信息归约或权重缓存；若 AscendNPU-IR 结构空间不足，再按团队安排转 OpenTileIR 重新验证。
