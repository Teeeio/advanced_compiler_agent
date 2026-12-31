# MLAVarlenFwdOp

[项目进度](../README.md) · [提交材料 a7b50f3b](https://github.com/Teeeio/advanced_compiler_agent/tree/a7b50f3b6983977a822312a3fe7fa0f5984a0e07/operators/MLAVarlenFwdOp/submission) · 2026-12-28

[![MLAVarlenFwdOp · MBU 与用例覆盖](../versions/MLAVarlenFwdOp/a7b50f3b6983977a822312a3fe7fa0f5984a0e07.svg)](../versions/MLAVarlenFwdOp/a7b50f3b6983977a822312a3fe7fa0f5984a0e07.svg)

**自动摘录**　本轮　补交lixing的迁移实现，wangsicheng接手 · 下一步　分别验证短序列和长序列的因果边界，确认变长偏移后跑完 4 例

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 wangsicheng · AscendNPU-IR

**本轮未实测**　共 4 例待验证，尚无正确性或性能结论。

**历史参考**　旧版 4 条记录平均 MBU 9.2471%，不计入本轮成绩。

**下一步**　分别验证短序列和长序列的因果边界，确认变长偏移后跑完 4 例。

**提交说明**　补交lixing的迁移实现，wangsicheng接手。旧仓 43376c19，当前清单 4 例均待复验。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-8x4k-bfloat16` | cu_seqlens 9 int32 · is_causal=True · k_nope 32768×128×128 bfloat16 · k_pe 32768×64 bfloat16 · lse 32768×128 float32 · o 32768×128×128 bfloat16 · q 32768×128×192 bfloat16 · v 32768×128×128 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-8x4k-float16` | cu_seqlens 9 int32 · is_causal=True · k_nope 32768×128×128 float16 · k_pe 32768×64 float16 · lse 32768×128 float32 · o 32768×128×128 float16 · q 32768×128×192 float16 · v 32768×128×128 float16 | — | 未提交 | — | — | — |
| `ds-v3-mixed-bfloat16` | cu_seqlens 7 int32 · is_causal=True · k_nope 32256×128×128 bfloat16 · k_pe 32256×64 bfloat16 · lse 32256×128 float32 · o 32256×128×128 bfloat16 · q 32256×128×192 bfloat16 · v 32256×128×128 bfloat16 | — | 未提交 | — | — | — |

### Kimi K2 · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-4x8k-bfloat16` | cu_seqlens 5 int32 · is_causal=True · k_nope 32768×64×128 bfloat16 · k_pe 32768×64 bfloat16 · lse 32768×64 float32 · o 32768×64×128 bfloat16 · q 32768×64×192 bfloat16 · v 32768×64×128 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### MLAVarlenFwdOp · 迁移经验

### 优化原理

按因果掩码有效区域平衡工作量，分块转换 BF16，减少尾块空算。比较不同长度时保留各自的有效序列边界。

### 实测结果

本次未上卡。下表仅索引[旧仓原始记录](https://github.com/xiaolv-667/advanced_compiler_agent/blob/43376c19a37a2e508d2741dd9140585365466ef1/03-算子交付/MLAVarlenFwdOp/perf/perf_records.jsonl)，旧版 4 条记录的 MBU 均值为 9.2471%。同名仅表示 ID 相同，不能据此认定参数、实现或环境一致。下表 MBU 单位为百分比，横线表示无对应记录。

| 用例 ID | 旧仓耗时 µs | 旧仓 MBU | 历史对应情况 |
|---|---:|---:|---|
| `ds-v3-8x4k-bfloat16` | 25483.6940 | 11.9018 | 同名待核 |
| `ds-v3-8x4k-float16` | 23256.7760 | 13.0414 | 同名待核 |
| `ds-v3-mixed-bfloat16` | 58158.1860 | 5.1336 | 同名待核 |
| `kimi-k2-4x8k-bfloat16` | 21959.9730 | 6.9117 | 同名待核 |

### 局限与回退

历史覆盖 4 例。平均值较低，不能凭单个长序列的总耗时下降判断整体收益。旧记录的编译和运行环境不一致，缺少符合本轮要求的完整证据。若候选异常，保留失败日志并在干净的固定基座上对照，单独记录对照版本。

### 下一步

分别验证短序列和长序列的因果边界，确认变长偏移后跑完 4 例。
