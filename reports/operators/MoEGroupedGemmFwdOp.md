# MoEGroupedGemmFwdOp

[项目进度](../README.md) · [提交材料 2da27960](https://github.com/Teeeio/advanced_compiler_agent/tree/2da2796097baa04a247c8da9498eb11db82e2d35/operators/MoEGroupedGemmFwdOp/submission) · 2026-12-28

[![MoEGroupedGemmFwdOp · MBU 与用例覆盖](../versions/MoEGroupedGemmFwdOp/2da2796097baa04a247c8da9498eb11db82e2d35.svg)](../versions/MoEGroupedGemmFwdOp/2da2796097baa04a247c8da9498eb11db82e2d35.svg)

**自动摘录**　本轮　宽 N 分块、静态 N 尾块、宽 silu 输出 tile、权重流式提示与 ds 大输出 L2 控制合并进分组… · 下一步　保持当前实现；等待维护者按正式锁频协议复测 17 例并核对环境与源码指纹

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 wangyikang · AscendNPU-IR

**本轮验证**　共 17 例，正确性通过 17 例。

**平均 MBU 95.389%**，相对 90% 目标的余量为 5.389 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 17 例中，14 例的 MBU 达到 90%。最低的两例依次为 `qwen3-30b-ep8-decode-bfloat16`（78.056%）、`qwen3-30b-ep8-routed256-bfloat16`（87.614%）。

**下一步**　保持当前实现；等待维护者按正式锁频协议复测 17 例并核对环境与源码指纹。

**提交说明**　17 例全部正确且已测，平均 MBU 95.388% 达到 90% 目标。宽 N 分块、静态 N 尾块、宽 silu 输出 tile、权重流式提示与 ds 大输出 L2 控制合并进分组 GEMM。

[本路线历史最佳 95.389%](https://github.com/Teeeio/advanced_compiler_agent/commit/2da2796097baa04a247c8da9498eb11db82e2d35)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 9/9 · MBU 99.674%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-down-bfloat16` | a 4096×2048 bfloat16 · b 256×7168×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×7168 bfloat16 | 0.0002441 | tileops | 4658.398 | 101.855% | +11.855 |
| `ds-v3-decode-down-bfloat16-float32` | a 4096×2048 bfloat16 · b 256×7168×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · out_dtype=float32 · output 4096×7168 float32 | 8.196e-08 | tileops | 4754.057 | 100.577% | +10.577 |
| `ds-v3-decode-mlp-up-bfloat16` | a 4096×7168 bfloat16 · b 256×4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×4096 bfloat16 | 0.0004883 | tileops | 9393.892 | 100.628% | +10.628 |
| `ds-v3-decode-mlp-up-float16` | a 4096×7168 float16 · b 256×4096×7168 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×4096 float16 | 0.0001221 | tileops | 9392.787 | 100.640% | +10.640 |
| `ds-v3-decode-swiglu-bfloat16` | a 4096×7168 bfloat16 · activation=silu_and_mul · b 256×4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×2048 bfloat16 | 6.104e-05 | tileops | 9434.989 | 100.079% | +10.079 |
| `ds-v3-ep8-masked-bfloat16` | a 32×128×7168 bfloat16 · b 32×4096×7168 bfloat16 · layout={'masked': {'max_m': 128}} · layout_metadata 32 int32 · output 32×128×4096 bfloat16 | 3.39e+38 | tileops | 1228.139 | 99.147% | +9.147 |
| `ds-v3-prefill-down-bfloat16` | a 32768×2048 bfloat16 · b 256×7168×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×7168 bfloat16 | 0.0004883 | tileops | 5354.813 | 94.777% | +4.777 |
| `ds-v3-prefill-mlp-up-bfloat16` | a 32768×7168 bfloat16 · b 256×4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×4096 bfloat16 | 0.0004883 | tileops | 9877.086 | 99.793% | +9.793 |
| `ds-v3-prefill-swiglu-bfloat16` | a 32768×7168 bfloat16 · activation=silu_and_mul · b 256×4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×2048 bfloat16 | 3.052e-05 | tileops | 9815.293 | 99.566% | +9.566 |

### GPT-OSS-120B · 性能已测 4/4 · MBU 93.396%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-t4096-down-bfloat16` | a 16384×2880 bfloat16 · b 128×2880×2880 bfloat16 · bias 128×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 16384×2880 bfloat16 | 0.03125 | tileops | 1619.269 | 89.271% | -0.729 |
| `gpt-oss-120b-t4096-up-bfloat16` | a 16384×2880 bfloat16 · activation=swigluoai · b 128×5760×2880 bfloat16 · bias 128×5760 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 16384×2880 bfloat16 | 0.25 | tileops | 3075.554 | 90.166% | +0.166 |
| `gpt-oss-120b-t64-down-bfloat16` | a 256×2880 bfloat16 · b 128×2880×2880 bfloat16 · bias 128×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 256×2880 bfloat16 | 0.01562 | tileops | 1372.555 | 96.856% | +6.856 |
| `gpt-oss-120b-t64-up-bfloat16` | a 256×2880 bfloat16 · activation=swigluoai · b 128×5760×2880 bfloat16 · bias 128×5760 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 256×2880 bfloat16 | 0.125 | tileops | 2730.966 | 97.291% | +7.291 |

### GPT-OSS-20B · 性能已测 2/2 · MBU 92.645%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-20b-t1024-down-bfloat16` | a 4096×2880 bfloat16 · b 32×2880×2880 bfloat16 · bias 32×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 32 int32 · output 4096×2880 bfloat16 | 0.01562 | tileops | 393.000 | 91.955% | +1.955 |
| `gpt-oss-20b-t1024-up-bfloat16` | a 4096×2880 bfloat16 · activation=swigluoai · b 32×5760×2880 bfloat16 · bias 32×5760 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 32 int32 · output 4096×2880 bfloat16 | 0.25 | tileops | 742.781 | 93.335% | +3.335 |

### Qwen3-30B · 性能已测 2/2 · MBU 82.835%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-30b-ep8-decode-bfloat16` | a 8×2048 bfloat16 · b 16×1536×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 16 int32 · output 8×1536 bfloat16 | 2.98e-08 | tileops | 40.347 | 78.056% | -11.944 |
| `qwen3-30b-ep8-routed256-bfloat16` | a 256×2048 bfloat16 · b 16×1536×2048 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 16 int32 · output 256×1536 bfloat16 | 0.0002441 | tileops | 73.118 | 87.614% | -2.386 |

## 提交者的分析与经验

### 优化原理

MoEGroupedGemm 按路由元数据把多个专家的矩阵乘批量执行。候选保留前序的分桶、SIMD 融合尾处理与低精度 gated staging 路径，并进一步做四类改动：一是按 950PR 的 28 个 Cube 核重新规划 N 向分块，ds 预填 up/swiglu 使用更宽的 N tile 和更小 MAD 步长，ds 预填 down 使用 384 列分块，gpt-oss 大形状使用 256/480 列分块，减少每个专家的 A 行重复搬运；二是为 bias_full、swigluoai_full、silu_tail 增加静态 N 尾块分支，尾块只搬有效权重并只写有效输出列；三是把 stacked silu tail 的输出 tile 从 128 扩到 256，使每个专家的 A 搬运次数减半；四是对流式权重搬运加 `NOTALLOC_KEEP`，对 ds 预填 up/down 及 silu tail 的大输出加 `NOTALLOC_PI`，避免数 GB 权重和数百 MB 输出挤掉复用的 A tile。gpt-oss 融合输出实测默认写入更快，保留默认 L2 策略。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `environment.json` 同一环境和 `development-only-unlocked` 口径（预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集）复测全部 17 个官方用例：17/17 正确性通过，`masked` 布局按有效行校验通过（官方 `max_abs_err` 字段为填充哨兵值 3.3895e+38，其余用例最大绝对误差在 8.2e-8～0.25 之间）。17 例等权平均 MBU 为 **95.388%**，平均逐例耗时 4350.41 µs，超过 90% 目标。

逐例代表值：`ds-v3-prefill-mlp-up-bfloat16` 9877.09 µs / MBU 99.79%，`ds-v3-prefill-swiglu-bfloat16` 9815.29 µs / MBU 99.57%，`ds-v3-prefill-down-bfloat16` 5354.81 µs / MBU 94.78%，`gpt-oss-20b-t1024-up-bfloat16` 742.78 µs / MBU 93.33%，`gpt-oss-20b-t1024-down-bfloat16` 393.00 µs / MBU 91.95%，`ds-v3-ep8-masked-bfloat16` 1228.14 µs / MBU 99.15%。与上一候选 3+3 A/B 对照相比，`gpt-oss-20b-t1024-up-bfloat16` 从 892.43 降到 742.78 µs，`gpt-oss-20b-t1024-down-bfloat16` 从 465.47 降到 393.00 µs；17 例平均逐例延迟下降约 6.4%。

### 局限与回退

`qwen3-30b-ep8-decode-bfloat16` 的 MBU 只有 78.06%（40.35 µs），`qwen3-30b-ep8-routed256-bfloat16` 为 87.61%（73.12 µs），`gpt-oss-120b-t4096-down-bfloat16` 为 89.27%（1619.27 µs），是当前低于 90% 的用例。部分 decode 用例（如 `ds-v3-decode-down-bfloat16` 101.85%）的输出较小，写回可留在 L2，声明字节仍全部计入，因此 MBU 略高于 100%，不能解读为真实 HBM 带宽超过 1.6 TB/s。gpt-oss 融合输出加 `NOTALLOC_PI` 的尝试会变慢（如 20b up 743→789 µs），因此只在 ds 预填与 silu tail 开启；A 输入持久化提示、metadata 发射合并也未采用。计时未锁频，宿主机独占情况未核实；若需要回退，共享 `GroupedGemmFwdOp` 的旧路径保持原有默认行为。

### 下一步

保持当前候选实现，等待维护者按正式锁频协议复测 17 例并核对环境与源码指纹。后续优先核查 `qwen3-30b-ep8-decode-bfloat16` 与 `gpt-oss-120b-t4096-down-bfloat16` 这两个低于 90% 的形状，确认是否值得在 OpenTileIR 路线上重做小块解码与 epilogue；否则不再做小参数微调。
