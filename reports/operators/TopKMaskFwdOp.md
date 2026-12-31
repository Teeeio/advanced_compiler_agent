# TopKMaskFwdOp

[项目进度](../README.md) · [提交材料 47311540](https://github.com/Teeeio/advanced_compiler_agent/tree/47311540ef5dae4427ce1f9560f034321bc7f664/operators/TopKMaskFwdOp/submission) · 2026-12-29

[![TopKMaskFwdOp · MBU 与用例覆盖](../versions/TopKMaskFwdOp/47311540ef5dae4427ce1f9560f034321bc7f664.svg)](../versions/TopKMaskFwdOp/47311540ef5dae4427ce1f9560f034321bc7f664.svg)

**自动摘录**　本轮　OpenTileIR 路线重建：首块保序键抽样起点、键空间牛顿/割线选阈值与整范围二分回退… · 瓶颈　没有硬件直方图原语，需多次整行统计，平均 MBU 仍低

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 9 例，正确性通过 9 例。

**平均 MBU 11.995%**，距 90% 目标还差 78.005 个百分点。

已测 9 例中，0 例的 MBU 达到 90%。最低的两例依次为 `llama-8b-b1-float32`（0.114%）、`llama-8b-b1-bfloat16`（0.739%）。

**当前阻塞**　没有硬件直方图原语，需多次整行统计，平均 MBU 仍低；混合 k 大值行回退整范围二分决定 gpt2/deepseek 延迟；批量较大用例已快于 torch.topk 加掩码。

**下一步**　优先在 OpenTileIR 侧寻找分桶/计数原语替代每行多遍整行扫描，并把混合大 k 行改为自适应分桶；以 b256/qwen 逐位正确且平均 MBU 超过 15% 为门槛。

**提交说明**　OpenTileIR 路线重建：首块保序键抽样起点、键空间牛顿/割线选阈值与整范围二分回退，整行计数和末遍掩码直接与解码阈值值比较、无需整行键工作区。9 例全部验证通过且掩码逐位一致，平均 MBU 12.00%，远低于旧路线 65.83% 与 90% 目标。

[本路线历史最佳 11.995%](https://github.com/Teeeio/advanced_compiler_agent/commit/47311540ef5dae4427ce1f9560f034321bc7f664)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 2/2 · MBU 2.864%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deepseek-v3-b17-mixed-bfloat16` | k 17 int32 · logits 17×129280 bfloat16 · masked_logits 17×129280 bfloat16 | 0 | opentile | 137.174 | 4.005% | -85.995 |
| `gpt2-b17-mixed-float16` | k 17 int32 · logits 17×50257 float16 · masked_logits 17×50257 float16 | 0 | opentile | 124.002 | 1.723% | -88.277 |

### GPT-OSS-120B · 性能已测 1/1 · MBU 16.672%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-b64-bfloat16` | k 64 int32 · logits 64×201088 bfloat16 · masked_logits 64×201088 bfloat16 | 0 | opentile | 192.988 | 16.672% | -73.328 |

### Llama 8B · 性能已测 5/5 · MBU 13.153%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1-bfloat16` | k 1 int32 · logits 1×128256 bfloat16 · masked_logits 1×128256 bfloat16 | 0 | opentile | 43.370 | 0.739% | -89.261 |
| `llama-8b-b1-float32` | k 1 int32 · logits 1×128256 float32 · masked_logits 1×128256 float32 | 0 | opentile | 564.175 | 0.114% | -89.886 |
| `llama-8b-b256-bfloat16` | k 256 int32 · logits 256×128256 bfloat16 · masked_logits 256×128256 bfloat16 | 0 | opentile | 291.780 | 28.132% | -61.868 |
| `llama-8b-b256-float16` | k 256 int32 · logits 256×128256 float16 · masked_logits 256×128256 float16 | 0 | opentile | 439.756 | 18.666% | -71.334 |
| `llama-8b-b64-bfloat16` | k 64 int32 · logits 64×128256 bfloat16 · masked_logits 64×128256 bfloat16 | 0 | opentile | 113.300 | 18.112% | -71.888 |

### Qwen3-235B · 性能已测 1/1 · MBU 19.793%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128-bfloat16` | k 128 int32 · logits 128×151936 bfloat16 · masked_logits 128×151936 bfloat16 | 0 | opentile | 245.639 | 19.793% | -70.207 |

## 提交者的分析与经验

### TopKMaskFwdOp · OpenTileIR 经验

### 优化原理

OpenTileIR 没有暴露硬件直方图/排序原语，因此改为软件选阈值：首块用保序位键抽取不同最大值作为起点，用当前计数在键解码出的浮点值/指数上做牛顿或线性割线更新阈值，同时维护上下界；迭代预算结束前若未收敛则退回整范围二分，保证阈值精确。随后每次整行计数和最后一遍掩码都直接读取原始 logits，与阈值键解码出的浮点值比较，省掉整行键工作区的写入与读取；所有分块读写不带掩码，尾块与上一块重叠并在寄存器里排除重叠通道，避免一维掩码导致逐元素标量化。OpenTileAS 补的一维满宽单位步长搬运接受条件让这些连续块生成整块 DMA。

### 实测结果

官方 Verify 9/9 通过，输出掩码与参考逐位一致（最大绝对误差 0）。3 次预热、15 次采样开发协议 9 例等权平均 MBU 12.00%，平均耗时 239.1 微秒；`llama-8b-b256-bfloat16` 约 28.1% MBU、`llama-8b-b256-float16` 约 18.7%、`qwen3-235b-b128-bfloat16` 约 19.8%、`gpt-oss-120b-b64-bfloat16` 约 16.7%。批量较大用例比直接 `torch.topk` 加掩码更快；与旧 AscendNPU-IR 硬件直方图记录 65.83% 相比仍有明显差距。

### 局限与回退

首版固定抽样排名区间在首块极值聚集时经常超出 `k`，退化成 16 次整行二分，平均仅 2.99% MBU；自适应牛顿/割线版首个 15 样本版本平均 10.56% MBU。去掉整行键工作区但每遍从原始 logits 重算键会慢 20%～35%，已回退；最终改为整行计数和掩码直接与阈值键解码出的浮点值比较，免去键工作区读写并把平均提高到 12.00%，批量大例 `llama-8b-b256-bfloat16` 从 24.1% 提高到 28.1%。混合 `k` 且 `k` 较大的行（如 `gpt2-b17-mixed-float16`、`deepseek-v3-b17-mixed-bfloat16`）仍走整范围二分，决定这些用例延迟；无硬件直方图时单行多遍扫描是主要瓶颈。

### 下一步

最值得再测的是在 OpenTileIR 侧暴露或模拟更粗粒度的计数原语（如分桶统计）以减少整行扫描次数，或把混合 `k` 的大 `k` 行做自适应分桶；门禁是在 `llama-8b-b256-bfloat16` 与 `qwen3-235b-b128-bfloat16` 上保持逐位正确并把平均 MBU 提到 15% 以上。
