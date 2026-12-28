# IndexedExpertMLPFwdOp

[项目进度](../README.md) · [提交材料 9529e81e](https://github.com/Teeeio/advanced_compiler_agent/tree/9529e81ea25c43d445a85a7136f54aaf3d40f105/operators/IndexedExpertMLPFwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 8 例待验证，尚无正确性或性能结论。

**历史参考**　旧版 8 条记录平均 MBU 94.4167%，不计入本轮成绩。

**下一步**　分别验证 t1 直连和 t32、t64 分组路径，核对实际加载的四个入口及两种精度，再测全部 8 例。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。交付内核与现场适配层，当前清单 8 例均待复验。

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### DeepSeek-V3 · 共 6 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-t1-bfloat16` | hidden_states 1×7168 bfloat16 · output 1×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 1×8 int32 · topk_weights 1×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-t1-float16` | hidden_states 1×7168 float16 · output 1×7168 float16 · routed_scaling_factor=1.0 · topk_ids 1×8 int32 · topk_weights 1×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | — | 未提交 | — | — | — |
| `ds-v3-t32-bfloat16` | hidden_states 32×7168 bfloat16 · output 32×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-t32-float16` | hidden_states 32×7168 float16 · output 32×7168 float16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | — | 未提交 | — | — | — |
| `ds-v3-t64-bfloat16` | hidden_states 64×7168 bfloat16 · output 64×7168 bfloat16 · routed_scaling_factor=1.0 · topk_ids 64×8 int32 · topk_weights 64×8 float32 · w_down 256×7168×2048 bfloat16 · w_gate_up 256×4096×7168 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-t64-float16` | hidden_states 64×7168 float16 · output 64×7168 float16 · routed_scaling_factor=1.0 · topk_ids 64×8 int32 · topk_weights 64×8 float32 · w_down 256×7168×2048 float16 · w_gate_up 256×4096×7168 float16 | — | 未提交 | — | — | — |

### Qwen3-235B · 共 2 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-t32-bfloat16` | hidden_states 32×4096 bfloat16 · output 32×4096 bfloat16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 128×4096×1536 bfloat16 · w_gate_up 128×3072×4096 bfloat16 | — | 未提交 | — | — | — |
| `qwen3-235b-t32-float16` | hidden_states 32×4096 float16 · output 32×4096 float16 · routed_scaling_factor=1.0 · topk_ids 32×8 int32 · topk_weights 32×8 float32 · w_down 128×4096×1536 float16 · w_gate_up 128×3072×4096 float16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### IndexedExpertMLPFwdOp · 迁移经验

### 优化原理

单 token 直接计算，多 token 先按专家分组，再做门控、下投影和加权归约。旧报告的小批量收益不能外推到 t32、t64。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/IndexedExpertMLPFwdOp/perf/perf_records.jsonl)，旧版 8 条记录的 MBU 均值为 94.4167%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `ds-v3-t1-bfloat16` | 462.4170 | 95.2430 | 同名待核 |
| `ds-v3-t1-float16` | 462.0000 | 95.3290 | 同名待核 |
| `ds-v3-t32-bfloat16` | 9671.0000 | 90.5135 | 同名待核 |
| `ds-v3-t32-float16` | 9370.7000 | 93.4142 | 同名待核 |
| `ds-v3-t64-bfloat16` | 12905.4830 | 93.8531 | 同名待核 |
| `ds-v3-t64-float16` | 12541.5330 | 96.5767 | 同名待核 |
| `qwen3-235b-t32-bfloat16` | 2864.6000 | 93.9023 | 同名待核 |
| `qwen3-235b-t32-float16` | 2787.4500 | 96.5013 | 同名待核 |

### 局限与回退

旧记录指向含 torch.bmm 的默认实现，无法证明所记耗时来自本次 TileLang 实现。适配层的两项注册名已与固定基座对齐。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

分别验证 t1 直连和 t32、t64 分组路径，核对实际加载的四个入口及两种精度，再测全部 8 例。
