# MoEPostPermuteFwdOp

[项目进度](../README.md) · [提交材料 6bf32215](https://github.com/Teeeio/advanced_compiler_agent/tree/6bf322156884d9ebc5ec466d7f0ad2cb660eb506/operators/MoEPostPermuteFwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 9 例待验证，尚无正确性或性能结论。

**历史参考**　旧版 7 条记录平均 MBU 21.2289%，不计入本轮成绩。

**下一步**　先测 decode-t32-bfloat16-bfloat16 和 decode-t32-float16-float16，核对输出类型及缩放只执行一次。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。交付内核与现场适配层，当前清单 9 例均待复验。

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 共 6 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `decode-t32-bfloat16` | expert_output 64×128 bfloat16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 32×128 bfloat16 · topk_weights 32×2 float32 | — | 未提交 | — | — | — |
| `decode-t32-bfloat16-bfloat16` | expert_output 64×128 bfloat16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · out_dtype=bfloat16 · output 32×128 bfloat16 · topk_weights 32×2 float32 | — | 未提交 | — | — | — |
| `decode-t32-float16` | expert_output 64×128 float16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 32×128 float16 · topk_weights 32×2 float32 | — | 未提交 | — | — | — |
| `decode-t32-float16-float16` | expert_output 64×128 float16 · inverse_indices 64 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · out_dtype=float16 · output 32×128 float16 · topk_weights 32×2 float32 | — | 未提交 | — | — | — |
| `prefill-t512-bfloat16` | expert_output 1024×128 bfloat16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 512×128 bfloat16 · topk_weights 512×2 float32 | — | 未提交 | — | — | — |
| `prefill-t512-float16` | expert_output 1024×128 float16 · inverse_indices 1024 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 512×128 float16 · topk_weights 512×2 float32 | — | 未提交 | — | — | — |

### DeepSeek-V3 · 共 2 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-ep8-t100-bfloat16` | expert_output 800×7168 bfloat16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 100×7168 bfloat16 · topk_weights 100×8 float32 | — | 未提交 | — | — | — |
| `ds-v3-ep8-t100-float16` | expert_output 800×7168 float16 · inverse_indices 800 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 100×7168 float16 · topk_weights 100×8 float32 | — | 未提交 | — | — | — |

### Qwen3-30B · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-30b-ep8-b1-bfloat16` | expert_output 8×2048 bfloat16 · inverse_indices 8 int32 · layout={'contiguous': {'alignment': 1, 'metadata_kind': 'physical_psum', 'packing': 'tight'}} · output 1×2048 bfloat16 · topk_weights 1×8 float32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### MoEPostPermuteFwdOp · 迁移经验

### 优化原理

将 8 路加权归约放在同一轮向量计算中，避免中间累加张量。核对反向索引、权重和缩放的参数顺序。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/MoEPostPermuteFwdOp/perf/perf_records.jsonl)，旧版 7 条记录的 MBU 均值为 21.2289%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `decode-t32-bfloat16` | 2.5830 | 0.6070 | 同名待核 |
| `decode-t32-bfloat16-bfloat16` | — | — | 缺同名记录 |
| `decode-t32-float16` | 2.6330 | 0.5955 | 同名待核 |
| `decode-t32-float16-float16` | — | — | 缺同名记录 |
| `ds-v3-ep8-t100-bfloat16` | 11.4170 | 70.6665 | 同名待核 |
| `ds-v3-ep8-t100-float16` | 11.5830 | 69.6538 | 同名待核 |
| `prefill-t512-bfloat16` | 8.0500 | 3.1165 | 同名待核 |
| `prefill-t512-float16` | 7.9330 | 3.1625 | 同名待核 |
| `qwen3-30b-ep8-b1-bfloat16` | 2.8830 | 0.8006 | 同名待核 |

### 局限与回退

旧记录的实现摘要与找到的交付件不一致。旧版仅 7 例，现有 9 例，两个明确输出类型的 t32 用例缺记录。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

先测 decode-t32-bfloat16-bfloat16 和 decode-t32-float16-float16，核对输出类型及缩放只执行一次。
