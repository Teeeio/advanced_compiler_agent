# GQADenseBwdOp

[项目进度](../README.md) · [提交材料 2303ea8e](https://github.com/Teeeio/advanced_compiler_agent/tree/2303ea8e8666e48f3fbbf4742a1b1b3095039dd9/operators/GQADenseBwdOp/submission) · 2026-12-31

[![GQADenseBwdOp · MFU 与用例覆盖](../versions/GQADenseBwdOp/2303ea8e8666e48f3fbbf4742a1b1b3095039dd9.svg)](../versions/GQADenseBwdOp/2303ea8e8666e48f3fbbf4742a1b1b3095039dd9.svg)

**自动摘录**　本轮　合并为三个内核，复用下三角 dS 并交错分配 K 块 · 下一步　分开测量 dK/dV、dQ 与行归约耗时，对照 dS 分块重算和全局暂存，补测 BF16 极值输入

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 wuzhipeng · OpenTileIR

**本轮验证**　共 16 例，正确性通过 16 例。

**平均 MFU 26.671%**，距 90% 目标还差 63.329 个百分点。

已测 16 例中，0 例的 MFU 达到 90%。最低的两例依次为 `llama-70b-short-float16`（18.570%）、`llama-70b-short-bfloat16`（19.300%）。

**下一步**　分开测量 dK/dV、dQ 与行归约耗时，对照 dS 分块重算和全局暂存，补测 BF16 极值输入。

**提交说明**　合并为三个内核，复用下三角 dS 并交错分配 K 块。16 例三项梯度均通过，调度优化将平均 MFU 从 22.92% 提至 26.67%。

[本路线历史最佳 26.671%](https://github.com/Teeeio/advanced_compiler_agent/commit/2303ea8e8666e48f3fbbf4742a1b1b3095039dd9)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 8/8 · MFU 26.177%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-long-bfloat16` | dk 1×2048×8×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×8×128 bfloat16 · is_causal=True · k 1×2048×8×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0625 | triton/opentile_ascend | 1393.415 | 32.577% | -57.423 |
| `llama-70b-long-float16` | dk 1×2048×8×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×8×128 float16 · is_causal=True · k 1×2048×8×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.007812 | triton/opentile_ascend | 1430.872 | 31.724% | -58.276 |
| `llama-70b-long-mha-bfloat16` | dk 1×2048×64×128 bfloat16 · do 1×2048×64×128 bfloat16 · dq 1×2048×64×128 bfloat16 · dv 1×2048×64×128 bfloat16 · is_causal=True · k 1×2048×64×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×64×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.01562 | triton/opentile_ascend | 1388.445 | 32.693% | -57.307 |
| `llama-70b-long-mha-float16` | dk 1×2048×64×128 float16 · do 1×2048×64×128 float16 · dq 1×2048×64×128 float16 · dv 1×2048×64×128 float16 · is_causal=True · k 1×2048×64×128 float16 · lse 1×64×2048 float32 · o 1×2048×64×128 float16 · q 1×2048×64×128 float16 · v 1×2048×64×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.003906 | triton/opentile_ascend | 1387.484 | 32.716% | -57.284 |
| `llama-70b-short-bfloat16` | dk 2×512×8×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×8×128 bfloat16 · is_causal=True · k 2×512×8×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0625 | triton/opentile_ascend | 294.002 | 19.300% | -70.700 |
| `llama-70b-short-float16` | dk 2×512×8×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×8×128 float16 · is_causal=True · k 2×512×8×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.007812 | triton/opentile_ascend | 305.546 | 18.570% | -71.430 |
| `llama-70b-short-mha-bfloat16` | dk 2×512×64×128 bfloat16 · do 2×512×64×128 bfloat16 · dq 2×512×64×128 bfloat16 · dv 2×512×64×128 bfloat16 · is_causal=True · k 2×512×64×128 bfloat16 · lse 2×64×512 float32 · o 2×512×64×128 bfloat16 · q 2×512×64×128 bfloat16 · v 2×512×64×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.03125 | triton/opentile_ascend | 271.112 | 20.929% | -69.071 |
| `llama-70b-short-mha-float16` | dk 2×512×64×128 float16 · do 2×512×64×128 float16 · dq 2×512×64×128 float16 · dv 2×512×64×128 float16 · is_causal=True · k 2×512×64×128 float16 · lse 2×64×512 float32 · o 2×512×64×128 float16 · q 2×512×64×128 float16 · v 2×512×64×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.003906 | triton/opentile_ascend | 271.397 | 20.907% | -69.093 |

### Llama 8B · 性能已测 8/8 · MFU 27.165%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-long-bfloat16` | dk 2×2048×8×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×8×128 bfloat16 · is_causal=True · k 2×2048×8×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.03125 | triton/opentile_ascend | 1376.597 | 32.975% | -57.025 |
| `llama-8b-long-float16` | dk 2×2048×8×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×8×128 float16 · is_causal=True · k 2×2048×8×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.007812 | triton/opentile_ascend | 1400.969 | 32.401% | -57.599 |
| `llama-8b-long-mha-bfloat16` | dk 2×2048×32×128 bfloat16 · do 2×2048×32×128 bfloat16 · dq 2×2048×32×128 bfloat16 · dv 2×2048×32×128 bfloat16 · is_causal=True · k 2×2048×32×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.03125 | triton/opentile_ascend | 1381.781 | 32.851% | -57.149 |
| `llama-8b-long-mha-float16` | dk 2×2048×32×128 float16 · do 2×2048×32×128 float16 · dq 2×2048×32×128 float16 · dv 2×2048×32×128 float16 · is_causal=True · k 2×2048×32×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×32×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.003906 | triton/opentile_ascend | 1382.765 | 32.828% | -57.172 |
| `llama-8b-short-bfloat16` | dk 4×512×8×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×8×128 bfloat16 · is_causal=True · k 4×512×8×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.0625 | triton/opentile_ascend | 253.452 | 22.387% | -67.613 |
| `llama-8b-short-float16` | dk 4×512×8×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×8×128 float16 · is_causal=True · k 4×512×8×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×8×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.007812 | triton/opentile_ascend | 259.970 | 21.826% | -68.174 |
| `llama-8b-short-mha-bfloat16` | dk 4×512×32×128 bfloat16 · do 4×512×32×128 bfloat16 · dq 4×512×32×128 bfloat16 · dv 4×512×32×128 bfloat16 · is_causal=True · k 4×512×32×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | 0.03125 | triton/opentile_ascend | 269.581 | 21.048% | -68.952 |
| `llama-8b-short-mha-float16` | dk 4×512×32×128 float16 · do 4×512×32×128 float16 · dq 4×512×32×128 float16 · dv 4×512×32×128 float16 · is_causal=True · k 4×512×32×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×32×128 float16 · window_size_left=-1 · window_size_right=-1 | 0.003906 | triton/opentile_ascend | 270.146 | 21.004% | -68.996 |

## 提交者的分析与经验

### GQADenseBwdOp · OpenTileIR

### 优化原理

因果掩码下，序列开头的 K 块需要处理更多 Q 块。每两个 KV 头为一组，交替正序和逆序分配 K 块，避免把长任务集中发出。各头仍覆盖每个 K 块一次，块内的归约顺序不变。

在此之前，将 #176 的七次调用合为三次。先按行计算输出与上游梯度的内积，再融合分数重算和 dK、dV 的计算，只保存 dS 的下三角块，最后复用它们求 dQ。LSE 按自然对数解释。三角工作区在本轮短、长序列中分别为 40、272 MiB。

### 实测结果

当前 950PR 开发协议下，16 例的 dQ、dK、dV 均通过检查。两个版本独立跑完全部用例，逐例取 15 次设备净耗时的平均值换算 MFU，再等权汇总。

| 每组 4 例 | 三核顺序分派 MFU | 三核交错分派 MFU |
|---|---:|---:|
| 短 GQA | 16.72% | 20.52% |
| 长 GQA | 28.23% | 32.42% |
| 短 MHA | 16.86% | 20.97% |
| 长 MHA | 29.85% | 32.77% |
| 全部 | 22.92% | 26.67% |

16 例均加快，逐例加速比几何平均 1.178 倍。单独初筛的两个 70B BF16 样本组未混入计分。相对同卡复测的 #176，llama-8b-short-bfloat16 从 2390.046 降到 253.452 μs，llama-8b-short-float16 从 2388.201 降到 259.970 μs。加速包含融合与调度两项变化，只有这两例有 #176 对照。

### 局限与回退

首个三核版本的 llama-70b-short-bfloat16 在 dK 有一个元素超差。加入残差点积后 dV 大量超差，已放弃。当前仅在 BF16 分组注意力的 dK 支路把 FP32 dS 和 Q 转为 FP16 做点积，保持 FP32 累加。dQ 仍读取 BF16 dS，输出类型不变。FP16 表示范围较小，固定输入通过不能证明极值输入安全。若出现溢出，应停止使用该路径，单独验证 BF16 残差计算和 dV 的相互影响。旧版见 #176。

平均 MFU 仍低于 90% 目标 63.33 个百分点。设备未锁频，未取得同输入 GPU 参考。若以每例中位耗时复算，平均 MFU 为 26.663%。本轮仅记开发进展。

### 下一步

分开测量三个内核，优先核查 dS 跨内核写回和读取耗时。用同卡同输入对照保留三角工作区与分块重算，检查两个版本的三个梯度，再比较全量结果。补充 BF16 大幅值和极小梯度测试。
