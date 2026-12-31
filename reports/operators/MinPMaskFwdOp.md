# MinPMaskFwdOp

[项目进度](../README.md) · [提交材料 21e711a7](https://github.com/Teeeio/advanced_compiler_agent/tree/21e711a7eba2fe32f6dc24c5b11d67b9c27af926/operators/MinPMaskFwdOp/submission) · 2026-12-31

[![MinPMaskFwdOp · MBU 与用例覆盖](../versions/MinPMaskFwdOp/21e711a7eba2fe32f6dc24c5b11d67b9c27af926.svg)](../versions/MinPMaskFwdOp/21e711a7eba2fe32f6dc24c5b11d67b9c27af926.svg)

**自动摘录**　本轮　按 batch 和词表长度切换分块方式 · 下一步　固定词表与 dtype，对照不同分片数的最大值归约和同步时间，复核阈值附近与负无穷输出

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 liqianrui · AscendNPU-IR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MBU 97.395%**，相对 90% 目标的余量为 7.395 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 8 例中，5 例的 MBU 达到 90%。最低的两例依次为 `llama-8b-b1-bfloat16`（10.297%）、`llama-8b-b1-float32`（17.175%）。

**下一步**　固定词表与 dtype，对照不同分片数的最大值归约和同步时间，复核阈值附近与负无穷输出。

**提交说明**　按 batch 和词表长度切换分块方式。小 batch 将行分给多个向量核并将分片留在 UB，中等 batch 成对保留半行，大 batch 用双缓冲重叠预取和归约。8/8 例通过全部输出及输入保护检查。等权平均 MBU 97.395%，其中 5 例达到 90%。

[本路线历史最佳 97.395%](https://github.com/Teeeio/advanced_compiler_agent/commit/21e711a7eba2fe32f6dc24c5b11d67b9c27af926)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 2/2 · MBU 108.248%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deepseek-v3-b17-bfloat16` | logits 17×129280 bfloat16 · masked_logits 17×129280 bfloat16 · min_p 17 float32 | 0 | tileops | 6.282 | 87.468% | -2.532 |
| `llama2-7b-b100-float16` | logits 100×32000 float16 · masked_logits 100×32000 float16 · min_p 100 float32 | 0 | tileops | 6.200 | 129.028% | +39.028 |

### Llama 8B · 性能已测 5/5 · MBU 83.729%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1-bfloat16` | logits 1×128256 bfloat16 · masked_logits 1×128256 bfloat16 · min_p 1 float32 | 0 | tileops | 3.114 | 10.297% | -79.703 |
| `llama-8b-b1-float32` | logits 1×128256 float32 · masked_logits 1×128256 float32 · min_p 1 float32 | 0 | tileops | 3.734 | 17.175% | -72.825 |
| `llama-8b-b256-bfloat16` | logits 256×128256 bfloat16 · masked_logits 256×128256 bfloat16 · min_p 256 float32 | 0 | tileops | 54.545 | 150.491% | +60.491 |
| `llama-8b-b256-float16` | logits 256×128256 float16 · masked_logits 256×128256 float16 · min_p 256 float32 | 0 | tileops | 59.187 | 138.687% | +48.687 |
| `llama-8b-b64-bfloat16` | logits 64×128256 bfloat16 · masked_logits 64×128256 bfloat16 · min_p 64 float32 | 0 | tileops | 20.119 | 101.997% | +11.997 |

### Qwen3-235B · 性能已测 1/1 · MBU 144.016%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128-bfloat16` | logits 128×151936 bfloat16 · masked_logits 128×151936 bfloat16 · min_p 128 float32 | 0 | tileops | 33.760 | 144.016% | +54.016 |

## 提交者的分析与经验

### MinPMaskFwdOp · AscendNPU-IR

### 优化原理

按 batch 和词表长度切换分块方式。小 batch 将行分给多个向量核并将分片留在 UB，中等 batch 成对保留半行，大 batch 用双缓冲重叠预取和归约。 旧包使用三轮各五次计时。新结果重新采集，每例保留一次连续的 15 个设备样本。

### 实测结果

8/8 例通过全部输出及输入保护检查。等权平均 MBU 97.395%，其中 5 例达到 90%。最低为 llama-8b-b1-bfloat16（10.297%），最高为 llama-8b-b256-bfloat16（150.491%）。

| case_id | 平均 μs | MFU | 有效 MBU | 最大绝对误差 |
|---|---:|---:|---:|---:|
| llama-8b-b1-bfloat16 | 3.114 | 0.022% | 10.297% | 0.0 |
| llama-8b-b1-float32 | 3.734 | 0.018% | 17.175% | 0.0 |
| llama-8b-b64-bfloat16 | 20.119 | 0.216% | 101.997% | 0.0 |
| llama-8b-b256-float16 | 59.187 | 0.293% | 138.687% | 0.0 |
| llama-8b-b256-bfloat16 | 54.545 | 0.318% | 150.491% | 0.0 |
| qwen3-235b-b128-bfloat16 | 33.760 | 0.304% | 144.016% | 0.0 |
| deepseek-v3-b17-bfloat16 | 6.282 | 0.185% | 87.468% | 0.0 |
| llama2-7b-b100-float16 | 6.200 | 0.273% | 129.028% | 0.0 |

按官方用例和种子对照 PyTorch NPU 参考。预热 3 次，每次调用前在计时窗口外冲刷 1 GiB，保留 15 次 FFTS 设备区间并集。各例用算术平均时延计算双指标，再对用例等权平均。固定分母为 378.4704 TFLOP/s 与 1.6 TB/s。有效 MBU 使用逻辑字节，包含可能由缓存承担的访问。

### 局限与回退

小 batch 的归约和同步难以由其他行摊薄。相同大小的张量也可能受词表切分和 dtype 影响。 平台默认频率，未执行锁频和同输入 GPU 对照。本轮为 S4 开发候选，正式验收另行复测。 表中保留全部低于目标的输入。旧口径记录仅用于追溯，见[原实现与变更](https://github.com/xiaolv-667/advanced_compiler_agent/pull/26)。

### 下一步

固定词表与 dtype，对照不同分片数的最大值归约和同步时间，复核阈值附近与负无穷输出。
