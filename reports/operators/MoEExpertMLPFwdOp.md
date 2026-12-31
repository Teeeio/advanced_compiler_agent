# MoEExpertMLPFwdOp

[项目进度](../README.md) · [提交材料 a6a1b319](https://github.com/Teeeio/advanced_compiler_agent/tree/a6a1b3196522915d0f28730f70a25d9fb2200317/operators/MoEExpertMLPFwdOp/submission) · 2026-12-28

[![MoEExpertMLPFwdOp · MBU 与用例覆盖](../versions/MoEExpertMLPFwdOp/a6a1b3196522915d0f28730f70a25d9fb2200317.svg)](../versions/MoEExpertMLPFwdOp/a6a1b3196522915d0f28730f70a25d9fb2200317.svg)

**自动摘录**　本轮　提交 MoE 封板收口 R27 配套实现（uniform_path、CV 融合与分型 tiling） · 下一步　保持当前实现；prefill 用例仍低于 90%，整体余量 0.87 个百分点…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 guoyihua · AscendNPU-IR

**本轮验证**　共 11 例，正确性通过 11 例。

**平均 MBU 90.868%**，相对 90% 目标的余量为 0.868 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 11 例中，7 例的 MBU 达到 90%。最低的两例依次为 `qwen3-235b-prefill-bfloat16`（81.188%）、`qwen3-235b-prefill-float16`（82.274%）。

**下一步**　保持当前实现；prefill 用例仍低于 90%，整体余量 0.87 个百分点，等待维护者按正式锁频协议复测 11 例并核对环境与源码指纹。

**提交说明**　S4 验收候选（开发口径）：11/11 正确且已测，平均 MBU 90.868% 达到 90% 目标。提交 MoE 封板收口 R27 配套实现（uniform_path、CV 融合与分型 tiling）；每例预热 3 次、1 GiB flush、15 次采样。

[本路线历史最佳 90.868%](https://github.com/Teeeio/advanced_compiler_agent/commit/a6a1b3196522915d0f28730f70a25d9fb2200317)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 4/4 · MBU 94.419%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-decode-bfloat16` | activation=silu_and_mul · expert_input 4096×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×7168 bfloat16 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 1.526e-05 | guoyihua | 14574.143 | 97.201% | +7.201 |
| `ds-v3-decode-float16` | activation=silu_and_mul · expert_input 4096×7168 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 4096×7168 float16 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | 1.907e-06 | guoyihua | 14615.038 | 96.929% | +6.929 |
| `ds-v3-prefill-bfloat16` | activation=silu_and_mul · expert_input 32768×7168 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×7168 bfloat16 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | 1.526e-05 | guoyihua | 15997.797 | 91.763% | +1.763 |
| `ds-v3-prefill-float16` | activation=silu_and_mul · expert_input 32768×7168 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 256 int32 · output 32768×7168 float16 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | 1.907e-06 | guoyihua | 15994.360 | 91.783% | +1.783 |

### GPT-OSS-120B · 性能已测 2/2 · MBU 90.152%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-120b-decode-bfloat16` | activation=swigluoai · b_down 128×2880 bfloat16 · b_gate_up 128×5760 bfloat16 · expert_input 256×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 256×2880 bfloat16 · w_down 128×2880×2880 bfloat16 · w_gate_up 128×5760×2880 bfloat16 | 0.25 | guoyihua | 4189.783 | 95.101% | +5.101 |
| `gpt-oss-120b-prefill-bfloat16` | activation=swigluoai · b_down 128×2880 bfloat16 · b_gate_up 128×5760 bfloat16 · expert_input 16384×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 16384×2880 bfloat16 · w_down 128×2880×2880 bfloat16 · w_gate_up 128×5760×2880 bfloat16 | 0.25 | guoyihua | 4812.808 | 85.203% | -4.797 |

### GPT-OSS-20B · 性能已测 1/1 · MBU 85.242%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `gpt-oss-20b-prefill-bfloat16` | activation=swigluoai · b_down 32×2880 bfloat16 · b_gate_up 32×5760 bfloat16 · expert_input 4096×2880 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 32 int32 · output 4096×2880 bfloat16 · w_down 32×2880×2880 bfloat16 · w_gate_up 32×5760×2880 bfloat16 | 0.25 | guoyihua | 1202.646 | 85.242% | -4.758 |

### Qwen3-235B · 性能已测 4/4 · MBU 89.080%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-decode-bfloat16` | activation=silu_and_mul · expert_input 4096×4096 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 4096×4096 bfloat16 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | 7.629e-06 | guoyihua | 3167.671 | 96.659% | +6.659 |
| `qwen3-235b-decode-float16` | activation=silu_and_mul · expert_input 4096×4096 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 4096×4096 float16 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | 9.537e-07 | guoyihua | 3182.823 | 96.199% | +6.199 |
| `qwen3-235b-prefill-bfloat16` | activation=silu_and_mul · expert_input 32768×4096 bfloat16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 32768×4096 bfloat16 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | 7.629e-06 | guoyihua | 4132.933 | 81.188% | -8.812 |
| `qwen3-235b-prefill-float16` | activation=silu_and_mul · expert_input 32768×4096 float16 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · layout_metadata 128 int32 · output 32768×4096 float16 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | 9.537e-07 | guoyihua | 4078.358 | 82.274% | -7.726 |

## 提交者的分析与经验

### 优化原理

MoEExpertMLPFwdOp 是 Ascend 950PR 上的 MoE 专家层前向算子，由两次分组矩阵乘、激活与重排组成。当前候选为 R27 封板配套实现：`grouped_gemm.py` 提供均匀路径 `uniform_path`，按形状选择 prefill/decode 分型 tile，Up GEMM 通过 `T.MixedKernel` + `T.dual_copy` 与门控激活做 CV 融合，权重搬运使用 `NOTALLOC_KEEP` 隔离 L2；分组矩阵乘以 28 个 Cube 核为持久网格，epilogue 使用 512 线程处理元数据、偏置与写回。`pre_permute.py`、`post_permute.py` 与 `staged.py` 提供路由重排和调用透传。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 11 个官方用例：11/11 正确，全部输出检查完整（最大绝对误差 9.5e-7～0.25，符合各自容差）；平均 MBU **90.868%**，达到 90% 目标。代表值：`qwen3-235b-decode-float16` 3182.8 µs / MBU 96.20%，`qwen3-235b-prefill-float16` 4078.4 µs / 82.27%，`ds-v3-decode-float16` 14615.0 µs / 96.93%，`ds-v3-prefill-float16` 15994.4 µs / 91.78%，`gpt-oss-120b-decode-bfloat16` 4189.8 µs / 95.10%，`gpt-oss-120b-prefill-bfloat16` 4812.8 µs / 85.20%。

### 局限与回退

prefill 用例（`qwen3-235b-prefill-*`、`gpt-oss-120b-prefill-bfloat16`、`gpt-oss-20b-prefill-bfloat16`）仍低于 90%，整体过线依赖 decode 用例，平均余量 0.87 个百分点。本次计时未锁频、宿主机独占未核实，需要正式锁频复测确认；此前 R25 旧快照在同一环境只测到 77.86%，说明必须使用 R27 配套文件（含 `call_spec.py`、`staged.py`、`fused_routed_expert.py`）。历史轮次未完成 GPU-vs-NPU 持平对比。

### 下一步

保持当前 R27 候选实现，等待维护者在独占、锁频的 950PR 上按 `ascend950-profiler-locked-v1` 复测 11 例，并核对 `environment.json`、源码指纹与逐例记录。若正式复测低于目标，优先复核 prefill 用例与均匀路径 `uniform_path` 的调度收益，并保留旧实现作回退。
