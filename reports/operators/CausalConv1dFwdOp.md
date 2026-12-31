# CausalConv1dFwdOp

[项目进度](../README.md) · [提交材料 8c65911d](https://github.com/Teeeio/advanced_compiler_agent/tree/8c65911d2130169116e4a79f3748225276d18e9c/operators/CausalConv1dFwdOp/submission) · 2026-12-28

[![CausalConv1dFwdOp · MBU 与用例覆盖](../versions/CausalConv1dFwdOp/8c65911d2130169116e4a79f3748225276d18e9c.svg)](../versions/CausalConv1dFwdOp/8c65911d2130169116e4a79f3748225276d18e9c.svg)

**自动摘录**　本轮　保留 Round 15 SIMD 实现 · 下一步　保持当前实现；4K 用例仍低于 90%，整体余量较小，等待维护者按正式锁频协议复测 5…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 guoyihua · AscendNPU-IR

**本轮验证**　共 5 例，正确性通过 5 例。

**平均 MBU 90.509%**，相对 90% 目标的余量为 0.509 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 5 例中，2 例的 MBU 达到 90%。最低的两例依次为 `mamba2-2.7b-pf4k-nost-bfloat16`（88.453%）、`mamba2-2.7b-prefill-4k-bfloat16`（88.909%）。

**下一步**　保持当前实现；4K 用例仍低于 90%，整体余量较小，等待维护者按正式锁频协议复测 5 例并核对环境与源码指纹。

**提交说明**　S4 验收候选（开发口径）：5/5 正确且已测（output、conv_state 全检查），平均 MBU 90.509% 达到 90% 目标。保留 Round 15 SIMD 实现；每例预热 3 次、1 GiB flush、15 次采样、mean_device_busy_union_ms。

[本路线历史最佳 90.509%](https://github.com/Teeeio/advanced_compiler_agent/commit/8c65911d2130169116e4a79f3748225276d18e9c)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 5/5 · MBU 90.509%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-2.7b-pf4k-nost-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 4×5376×3 bfloat16 · cu_seqlens 5 int32 · output 4096×5376 bfloat16 · weight 5376×4 bfloat16 · x 4096×5376 bfloat16 | 0 | guoyihua | 62.457 | 88.453% | -1.547 |
| `mamba2-2.7b-prefill-32k-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 8×5376×3 bfloat16 · cu_seqlens 9 int32 · has_initial_state 8 bool · output 32768×5376 bfloat16 · weight 5376×4 bfloat16 · x 32768×5376 bfloat16 | 0 | guoyihua | 479.120 | 91.993% | +1.993 |
| `mamba2-2.7b-prefill-4k-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 4×5376×3 bfloat16 · cu_seqlens 5 int32 · has_initial_state 4 bool · output 4096×5376 bfloat16 · weight 5376×4 bfloat16 · x 4096×5376 bfloat16 | 0 | guoyihua | 62.137 | 88.909% | -1.091 |
| `qwen3-next-pf4k-ragged-float16` | activation=silu · conv_state 4×8192×3 float16 · cu_seqlens 5 int32 · has_initial_state 4 bool · output 4096×8192 float16 · weight 8192×4 float16 · x 4096×8192 float16 | 0.0001221 | guoyihua | 94.049 | 89.499% | -0.501 |
| `qwen3-next-prefill-32k-float16` | activation=silu · conv_state 4×8192×3 float16 · cu_seqlens 5 int32 · has_initial_state 4 bool · output 32768×8192 float16 · weight 8192×4 float16 · x 32768×8192 float16 | 0.0004883 | guoyihua | 716.587 | 93.691% | +3.691 |

## 提交者的分析与经验

### 优化原理

CausalConv1dFwdOp 是 Ascend 950PR 上面向 Mamba2 prefill 的因果一维卷积前向算子，同时写出 `output` 与 `conv_state`。`mamba/causal_conv.py` 使用 56 个 Vector block 对齐硬件核数，边界 token 与内部 token 拆分处理，主体采用 256-channel 满宽 SIMD（`T.SimdVF`），权重和 bias 在 token tile 开始时常驻寄存器，SiLU 全程在 fp32 向量中完成，仅在写回前做一次窄化。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 5 个官方用例：5/5 正确，`output` 与 `conv_state` 两个输出均检查完整，最大绝对误差 0～4.88e-4；平均 MBU **90.509%**，达到 90% 目标。代表值：`mamba2-2.7b-prefill-4k-bfloat16` 62.14 µs / MBU 88.91%，`mamba2-2.7b-pf4k-nost-bfloat16` 62.46 µs / 88.45%，`mamba2-2.7b-prefill-32k-bfloat16` 479.12 µs / 91.99%，`qwen3-next-pf4k-ragged-float16` 94.05 µs / 89.50%，`qwen3-next-prefill-32k-float16` 716.59 µs / 93.69%。

### 局限与回退

三个 4K 用例仍低于 90%，整体过线依赖两个 32K 用例，平均余量只有 0.51 个百分点；本次未锁频、宿主机独占未核实，因此需要正式锁频复测确认稳定性。历史轮次未完成 GPU-vs-NPU 持平对比；历史上跳过 early State update 等收益不足的改动已回退，未纳入当前候选。

### 下一步

保持当前 Round 15 `b26b7a67` 实现，等待维护者在独占、锁频的 950PR 上按 `ascend950-profiler-locked-v1` 复测 5 例，并核对 `environment.json`、源码指纹与逐例记录。重点确认 4K 用例波动不会使整体 MBU 跌破 90%；若正式复测低于目标，则按 S3 记录卡点。
