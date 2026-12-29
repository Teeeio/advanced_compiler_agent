# TopKMaskFwdOp

[项目进度](../README.md) · [提交材料 3826d92a](https://github.com/Teeeio/advanced_compiler_agent/tree/3826d92a078e2580ff572d2fa9b374425ef5716f/operators/TopKMaskFwdOp/submission) · 2026-12-29

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 9 例，正确性通过 9 例。

**平均 MBU 10.564%**，距 90% 目标还差 79.436 个百分点。

已测 9 例中，0 例的 MBU 达到 90%。最低的两例依次为 `llama-8b-b1-float32`（0.111%）、`llama-8b-b1-bfloat16`（0.648%）。

**当前阻塞**　没有硬件直方图原语，需多次整行统计，平均 MBU 仍低；混合 k 大值行回退整范围二分决定 gpt2/deepseek 延迟；批量较大用例已快于 torch.topk 加掩码。

**下一步**　优先在 OpenTileIR 侧寻找分桶/计数原语替代每行多遍整行扫描，并把混合大 k 行改为自适应分桶；以 b256/qwen 逐位正确且平均 MBU 超过 15% 为门槛。

**提交说明**　OpenTileIR 路线重建：保序键工作区 + 抽样起点牛顿/割线选阈值 + 整范围二分回退，末遍无掩码重叠分块生成掩码。9 例全部验证通过且掩码逐位一致，平均 MBU 10.56%，远低于旧路线 65.83% 与 90% 目标。

[本路线历史最佳 10.564%](https://github.com/Teeeio/advanced_compiler_agent/commit/3826d92a078e2580ff572d2fa9b374425ef5716f)

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 性能已测 2/2 · MBU 2.601%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deepseek-v3-b17-mixed-bfloat16` | k 17 int32 · logits 17×129280 bfloat16 · masked_logits 17×129280 bfloat16 | 0 | opentile | 151.331 | 3.631% | -86.369 |
| `gpt2-b17-mixed-float16` | k 17 int32 · logits 17×50257 float16 · masked_logits 17×50257 float16 | 0 | opentile | 135.924 | 1.571% | -88.429 |

### GPT-OSS-120B · 性能已测 1/1 · MBU 15.643%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-b64-bfloat16` | k 64 int32 · logits 64×201088 bfloat16 · masked_logits 64×201088 bfloat16 | 0 | opentile | 205.678 | 15.643% | -74.357 |

### Llama 8B · 性能已测 5/5 · MBU 11.556%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-b1-bfloat16` | k 1 int32 · logits 1×128256 bfloat16 · masked_logits 1×128256 bfloat16 | 0 | opentile | 49.452 | 0.648% | -89.352 |
| `llama-8b-b1-float32` | k 1 int32 · logits 1×128256 float32 · masked_logits 1×128256 float32 | 0 | opentile | 576.304 | 0.111% | -89.889 |
| `llama-8b-b256-bfloat16` | k 256 int32 · logits 256×128256 bfloat16 · masked_logits 256×128256 bfloat16 | 0 | opentile | 344.458 | 23.830% | -66.170 |
| `llama-8b-b256-float16` | k 256 int32 · logits 256×128256 float16 · masked_logits 256×128256 float16 | 0 | opentile | 488.150 | 16.815% | -73.185 |
| `llama-8b-b64-bfloat16` | k 64 int32 · logits 64×128256 bfloat16 · masked_logits 64×128256 bfloat16 | 0 | opentile | 125.339 | 16.373% | -73.627 |

### Qwen3-235B · 性能已测 1/1 · MBU 16.456%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-b128-bfloat16` | k 128 int32 · logits 128×151936 bfloat16 · masked_logits 128×151936 bfloat16 | 0 | opentile | 295.449 | 16.456% | -73.544 |

## 提交者的分析与经验

### TopKMaskFwdOp · OpenTileIR 经验

### 优化原理

OpenTileIR 没有暴露硬件直方图/排序原语，因此改为软件选阈值：先把 `bf16/fp16` 按位映射为保序 `int16`、`fp32` 映射为保序 `int32` 写入工作区；每行从首块抽取不同最大值作为起点，用当前计数在键解码出的浮点值/指数上做牛顿或线性割线更新阈值，同时维护上下界；迭代预算结束前若未收敛则退回整范围二分，保证阈值精确。所有分块读写不带掩码，尾块与上一块重叠并在寄存器里排除重叠通道，避免一维掩码导致逐元素标量化。OpenTileAS 补的一维满宽单位步长搬运接受条件让这些连续块生成整块 DMA。

### 实测结果

官方 Verify 9/9 通过，输出掩码与参考逐位一致（最大绝对误差 0）。3 次预热、15 次采样开发协议 9 例等权平均 MBU 10.56%，平均耗时 263.6 微秒；`llama-8b-b256-bfloat16` 约 24.1% MBU、`llama-8b-b256-float16` 约 16.7%、`qwen3-235b-b128-bfloat16` 约 16.8%、`gpt-oss-120b-b64-bfloat16` 约 14.6%。批量较大用例比直接 `torch.topk` 加掩码更快；与旧 AscendNPU-IR 硬件直方图记录 65.83% 相比仍有明显差距。

### 局限与回退

首版固定抽样排名区间在首块极值聚集时经常超出 `k`，退化成 16 次整行二分，平均仅 2.99% MBU；自适应牛顿/割线版提升到约 10%。去掉键工作区、每遍从原始 logits 重算键会慢 20%～35%，已回退。混合 `k` 且 `k` 较大的行（如 `gpt2-b17-mixed-float16`、`deepseek-v3-b17-mixed-bfloat16`）仍走整范围二分，决定这些用例延迟；无硬件直方图时单行多遍扫描是主要瓶颈。

### 下一步

最值得再测的是在 OpenTileIR 侧暴露或模拟更粗粒度的计数原语（如分桶统计）以减少整行扫描次数，或把混合 `k` 的大 `k` 行做自适应分桶；门禁是在 `llama-8b-b256-bfloat16` 与 `qwen3-235b-b128-bfloat16` 上保持逐位正确并把平均 MBU 提到 15% 以上。
