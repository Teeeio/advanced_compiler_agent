# MoEPostPermuteFwdOp

[项目进度](../README.md) · [提交材料 d4829040](https://github.com/Teeeio/advanced_compiler_agent/tree/d4829040d002962baf69d85ac0f557ca1f53c91c/operators/MoEPostPermuteFwdOp/submission) · 2026-12-29

[![MoEPostPermuteFwdOp · MBU 与用例覆盖](../versions/MoEPostPermuteFwdOp/d4829040d002962baf69d85ac0f557ca1f53c91c.svg)](../versions/MoEPostPermuteFwdOp/d4829040d002962baf69d85ac0f557ca1f53c91c.svg)

**自动摘录**　本轮　OpenTileIR 路线重建：按输出 token 分隐藏维块、K 路权重静态展开加权累加… · 瓶颈　9 例中 5 个小用例声明字节仅 25～37 KB，约 2 微秒启动固定开销使单例 MBU 不足 1%

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 9 例，正确性通过 9 例。

**平均 MBU 18.190%**，距 90% 目标还差 71.810 个百分点。

已测 9 例中，0 例的 MBU 达到 90%。最低的两例依次为 `decode-t32-bfloat16-bfloat16`（0.706%）、`decode-t32-float16`（0.713%）。

**当前阻塞**　9 例中 5 个小用例声明字节仅 25～37 KB，约 2 微秒启动固定开销使单例 MBU 不足 1%；ds-v3-ep8-t100 约 75%，平均 90% 在现有用例下不可达。

**下一步**　重点优化 ds-v3-ep8-t100 两例隐藏维分块与权重预取，降低 prefill-t512 固定开销；以两例延迟下降且 9 例平均 MBU 提升为保留标准。

**提交说明**　OpenTileIR 路线重建：按输出 token 分隐藏维块、K 路权重静态展开加权累加，隐藏维整除时无掩码快速路径，支持输出 dtype 与缩放。9 例全部验证通过（误差 0），平均 MBU 18.19%，未达 90%。

[本路线历史最佳 18.190%](https://github.com/Teeeio/advanced_compiler_agent/commit/d4829040d002962baf69d85ac0f557ca1f53c91c)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 6/6 · MBU 2.250%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-t32-bfloat16` | expert_output 64×128 bfloat16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 32×128 bfloat16 · topk_weights 32×2 float32 | 0 | opentile | 2.099 | 0.747% | -89.253 |
| `decode-t32-bfloat16-bfloat16` | expert_output 64×128 bfloat16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · out_dtype=bfloat16 · output 32×128 bfloat16 · topk_weights 32×2 float32 | 0 | opentile | 2.219 | 0.706% | -89.294 |
| `decode-t32-float16` | expert_output 64×128 float16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 32×128 float16 · topk_weights 32×2 float32 | 0 | opentile | 2.199 | 0.713% | -89.287 |
| `decode-t32-float16-float16` | expert_output 64×128 float16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · out_dtype=float16 · output 32×128 float16 · topk_weights 32×2 float32 | 0 | opentile | 2.172 | 0.722% | -89.278 |
| `prefill-t512-bfloat16` | expert_output 1024×128 bfloat16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 512×128 bfloat16 · topk_weights 512×2 float32 | 0 | opentile | 4.730 | 5.304% | -84.696 |
| `prefill-t512-float16` | expert_output 1024×128 float16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 512×128 float16 · topk_weights 512×2 float32 | 0 | opentile | 4.726 | 5.309% | -84.691 |

### DeepSeek-V3 · 性能已测 2/2 · MBU 74.575%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-ep8-t100-bfloat16` | expert_output 800×7168 bfloat16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 100×7168 bfloat16 · topk_weights 100×8 float32 | 0.01562 | opentile | 10.702 | 75.386% | -14.614 |
| `ds-v3-ep8-t100-float16` | expert_output 800×7168 float16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 100×7168 float16 · topk_weights 100×8 float32 | 0.003906 | opentile | 10.938 | 73.763% | -16.237 |

### Qwen3-30B · 性能已测 1/1 · MBU 1.059%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-30b-ep8-b1-bfloat16` | expert_output 8×2048 bfloat16 · inverse_indices 8 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 1×2048 bfloat16 · topk_weights 1×8 float32 | 0 | opentile | 2.179 | 1.059% | -88.941 |

## 提交者的分析与经验

### MoEPostPermuteFwdOp · OpenTileIR 经验

### 优化原理

后置重排是每个输出 token 读取 `K` 个专家输出行、乘权重后求和。OpenTileIR 内核按输出 token 与隐藏维分块，`K` 路循环静态展开；隐藏维能被块大小整除时去掉掩码分支和零填充，直接连续加载与写出；同时支持指定输出 dtype 与 epilogue 缩放。

### 实测结果

官方 Verify 9/9 通过（最大绝对误差 0）。3 次预热、15 次采样开发协议 9 例等权平均 MBU 18.19%，平均耗时 4.7 微秒；`ds-v3-ep8-t100-float16`/`bfloat16` 约 10.8/10.8 微秒（MBU 约 74.6%/74.9%），`prefill-t512-float16`/`bfloat16` 约 4.6/4.7 微秒；小形状 `decode-t32-*` 约 2.1～2.6 微秒、`qwen3-30b-ep8-b1` 约 2.0 微秒。旧 AscendNPU-IR 路线记录 21.27% MBU。

### 局限与回退

9 例里 5 个小用例声明字节只有 25～37 KB，约 2 微秒的启动固定开销决定了 MBU 上限，平均 90% 目标不可达；`ds-v3-ep8-t100` 约 75% MBU，离带宽上限仍有距离。当前实现是纯 OpenTileIR 内核，没有额外回退分支；输入必须连续，非连续布局由调用方先整理。

### 下一步

重点放在 `ds-v3-ep8-t100-*` 两例的显存效率（尝试不同的隐藏维分块与权重预取/对齐）和 `prefill-t512` 的固定开销；以两例延迟下降且 9 例平均 MBU 提升为保留标准，同时保证输出 dtype 与缩放行为逐位一致。
