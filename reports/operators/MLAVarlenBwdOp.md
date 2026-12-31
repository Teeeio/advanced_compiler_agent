# MLAVarlenBwdOp

[项目进度](../README.md) · [提交材料 ea5dcd79](https://github.com/Teeeio/advanced_compiler_agent/tree/ea5dcd795ceb56044535730755ca551497a36255/operators/MLAVarlenBwdOp/submission) · 2026-12-29

[![MLAVarlenBwdOp · MBU 与用例覆盖](../versions/MLAVarlenBwdOp/ea5dcd795ceb56044535730755ca551497a36255.svg)](../versions/MLAVarlenBwdOp/ea5dcd795ceb56044535730755ca551497a36255.svg)

**自动摘录**　本轮　S1 迁移提交：收录最佳实现快照（旧交付 MLAVarlenBwdOp 内核，对应 perf9… · 下一步　按新仓官方 4 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 lvpanhao · AscendNPU-IR

**本轮未实测**　共 4 例待验证，尚无正确性或性能结论。

**下一步**　按新仓官方 4 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。

**提交说明**　S1 迁移提交：收录最佳实现快照（旧交付 MLAVarlenBwdOp 内核，对应 perf9 p0c-bn96-l0a-p，_bwd_kernel.py sha256 58e66923…），路线 AscendNPU-IR；尚未在新仓 950PR 开发环境复验。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-8x4k-bfloat16` | cu_seqlens_kv 9 int32 · cu_seqlens_q 9 int32 · dk 32768×128×192 bfloat16 · do 32768×128×128 bfloat16 · dq 32768×128×192 bfloat16 · dv 32768×128×128 bfloat16 · is_causal=True · k 32768×128×192 bfloat16 · lse 128×32768 float32 · o 32768×128×128 bfloat16 · q 32768×128×192 bfloat16 · v 32768×128×128 bfloat16 · validate_inputs=False | — | 未提交 | — | — | — |
| `ds-v3-8x4k-float16` | cu_seqlens_kv 9 int32 · cu_seqlens_q 9 int32 · dk 32768×128×192 float16 · do 32768×128×128 float16 · dq 32768×128×192 float16 · dv 32768×128×128 float16 · is_causal=True · k 32768×128×192 float16 · lse 128×32768 float32 · o 32768×128×128 float16 · q 32768×128×192 float16 · v 32768×128×128 float16 · validate_inputs=False | — | 未提交 | — | — | — |
| `ds-v3-mixed-bfloat16` | cu_seqlens_kv 7 int32 · cu_seqlens_q 7 int32 · dk 32256×128×192 bfloat16 · do 32256×128×128 bfloat16 · dq 32256×128×192 bfloat16 · dv 32256×128×128 bfloat16 · is_causal=True · k 32256×128×192 bfloat16 · lse 128×32256 float32 · o 32256×128×128 bfloat16 · q 32256×128×192 bfloat16 · v 32256×128×128 bfloat16 · validate_inputs=False | — | 未提交 | — | — | — |

### Kimi K2 · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-4x8k-bfloat16` | cu_seqlens_kv 5 int32 · cu_seqlens_q 5 int32 · dk 32768×64×192 bfloat16 · do 32768×64×128 bfloat16 · dq 32768×64×192 bfloat16 · dv 32768×64×128 bfloat16 · is_causal=True · k 32768×64×192 bfloat16 · lse 64×32768 float32 · o 32768×64×128 bfloat16 · q 32768×64×192 bfloat16 · v 32768×64×128 bfloat16 · validate_inputs=False | — | 未提交 | — | — | — |

## 提交者的分析与经验

本阶段尚未形成经验。
