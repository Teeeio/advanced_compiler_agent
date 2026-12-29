# MoEPostPermuteFwdOp

[项目进度](../README.md) · [提交材料 9f65e53b](https://github.com/Teeeio/advanced_compiler_agent/tree/9f65e53b93f6d5a493a1cbfadabf49301d3fb243/operators/MoEPostPermuteFwdOp/submission) · 2026-12-29

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S2 正确性验证 · 阻塞** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 9 例，正确性通过 9 例。

尚无性能实测，无法计算 9 例的平均 MBU。

**当前阻塞**　当前 NPU 设备健康为 Alarm 且利用率 100% 无进程，无法完成 15 样本性能取证；暂交 9/9 正确性记录（S2），性能仅有快速 3 样本 MBU 18.15%。

**下一步**　设备恢复后用 3 次预热、15 次采样补测升级 S3；重点优化 ds-v3-ep8-t100 隐藏维分块与权重预取、降低 prefill-t512 固定开销。

**提交说明**　OpenTileIR 路线重建：按输出 token 分隐藏维块、K 路权重静态展开加权累加，隐藏维整除时无掩码快速路径，支持输出 dtype 与缩放。9 例正确性全部通过（误差 0）；快速 3 样本平均 MBU 18.15%，未达 90%。

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 共 6 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-t32-bfloat16` | expert_output 64×128 bfloat16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 32×128 bfloat16 · topk_weights 32×2 float32 | 0 | 正确性通过 | — | — | — |
| `decode-t32-bfloat16-bfloat16` | expert_output 64×128 bfloat16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · out_dtype=bfloat16 · output 32×128 bfloat16 · topk_weights 32×2 float32 | 0 | 正确性通过 | — | — | — |
| `decode-t32-float16` | expert_output 64×128 float16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 32×128 float16 · topk_weights 32×2 float32 | 0 | 正确性通过 | — | — | — |
| `decode-t32-float16-float16` | expert_output 64×128 float16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · out_dtype=float16 · output 32×128 float16 · topk_weights 32×2 float32 | 0 | 正确性通过 | — | — | — |
| `prefill-t512-bfloat16` | expert_output 1024×128 bfloat16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 512×128 bfloat16 · topk_weights 512×2 float32 | 0 | 正确性通过 | — | — | — |
| `prefill-t512-float16` | expert_output 1024×128 float16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 512×128 float16 · topk_weights 512×2 float32 | 0 | 正确性通过 | — | — | — |

### DeepSeek-V3 · 共 2 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-ep8-t100-bfloat16` | expert_output 800×7168 bfloat16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 100×7168 bfloat16 · topk_weights 100×8 float32 | 0.01562 | 正确性通过 | — | — | — |
| `ds-v3-ep8-t100-float16` | expert_output 800×7168 float16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 100×7168 float16 · topk_weights 100×8 float32 | 0.003906 | 正确性通过 | — | — | — |

### Qwen3-30B · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-30b-ep8-b1-bfloat16` | expert_output 8×2048 bfloat16 · inverse_indices 8 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 1×2048 bfloat16 · topk_weights 1×8 float32 | 0 | 正确性通过 | — | — | — |

## 提交者的分析与经验

### MoEPostPermuteFwdOp · OpenTileIR 经验

### 优化原理

后置重排是每个输出 token 读取 `K` 个专家输出行、乘权重后求和。OpenTileIR 内核按输出 token 与隐藏维分块，`K` 路循环静态展开；隐藏维能被块大小整除时去掉掩码分支和零填充，直接连续加载与写出；同时支持指定输出 dtype 与 epilogue 缩放。

### 实测结果

官方 Verify 9/9 通过（最大绝对误差 0）。快速 3 样本开发协议 9 例等权平均 MBU 18.15%，平均耗时 4.6 微秒；`ds-v3-ep8-t100-float16`/`bfloat16` 约 10.8/10.8 微秒（MBU 约 74.6%/74.9%），`prefill-t512-float16`/`bfloat16` 约 4.6/4.7 微秒；小形状 `decode-t32-*` 约 2.1～2.6 微秒、`qwen3-30b-ep8-b1` 约 2.0 微秒。旧 AscendNPU-IR 路线记录 21.27% MBU。

### 局限与回退

9 例里 5 个小用例声明字节只有 25～37 KB，约 2 微秒的启动固定开销决定了 MBU 上限，平均 90% 目标不可达；`ds-v3-ep8-t100` 约 75% MBU，离带宽上限仍有距离。当前实现是纯 OpenTileIR 内核，没有额外回退分支；输入必须连续，非连续布局由调用方先整理。

### 下一步

重点放在 `ds-v3-ep8-t100-*` 两例的显存效率（尝试不同的隐藏维分块与权重预取/对齐）和 `prefill-t512` 的固定开销；以两例延迟下降且 9 例平均 MBU 提升为保留标准，同时保证输出 dtype 与缩放行为逐位一致。
