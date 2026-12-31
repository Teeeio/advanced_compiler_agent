# MLADenseBwdOp

[项目进度](../README.md) · [提交材料 b0597df9](https://github.com/Teeeio/advanced_compiler_agent/tree/b0597df9253ab6f43ca4977816228c61a321ac94/operators/MLADenseBwdOp/submission) · 2026-12-29

[![MLADenseBwdOp · MBU 与用例覆盖](../versions/MLADenseBwdOp/b0597df9253ab6f43ca4977816228c61a321ac94.svg)](../versions/MLADenseBwdOp/b0597df9253ab6f43ca4977816228c61a321ac94.svg)

**自动摘录**　本轮　S1 迁移提交：收录最佳实现快照（旧交付 MLADenseBwdOp 内核，对应 perf9… · 下一步　按新仓官方 5 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 lvpanhao · AscendNPU-IR

**本轮未实测**　共 5 例待验证，尚无正确性或性能结论。

**下一步**　按新仓官方 5 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。

**提交说明**　S1 迁移提交：收录最佳实现快照（旧交付 MLADenseBwdOp 内核，对应 perf9 p9-final-merged，_bwd_kernel.py sha256 604a54de…），路线 AscendNPU-IR；尚未在新仓 950PR 开发环境复验。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v2-lite-3k-bfloat16` | dk 4×3072×16×192 bfloat16 · do 4×3072×16×128 bfloat16 · dq 4×3072×16×192 bfloat16 · dv 4×3072×16×128 bfloat16 · is_causal=True · k 4×3072×16×192 bfloat16 · lse 4×16×3072 float32 · o 4×3072×16×128 bfloat16 · q 4×3072×16×192 bfloat16 · v 4×3072×16×128 bfloat16 | — | 未提交 | — | — | — |

### DeepSeek-V3 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-4k-bfloat16` | dk 1×4096×128×192 bfloat16 · do 1×4096×128×128 bfloat16 · dq 1×4096×128×192 bfloat16 · dv 1×4096×128×128 bfloat16 · is_causal=True · k 1×4096×128×192 bfloat16 · lse 1×128×4096 float32 · o 1×4096×128×128 bfloat16 · q 1×4096×128×192 bfloat16 · v 1×4096×128×128 bfloat16 | — | 未提交 | — | — | — |
| `ds-v3-4k-float16` | dk 1×4096×128×192 float16 · do 1×4096×128×128 float16 · dq 1×4096×128×192 float16 · dv 1×4096×128×128 float16 · is_causal=True · k 1×4096×128×192 float16 · lse 1×128×4096 float32 · o 1×4096×128×128 float16 · q 1×4096×128×192 float16 · v 1×4096×128×128 float16 | — | 未提交 | — | — | — |
| `ds-v3-b2-8k-bfloat16` | dk 2×8192×128×192 bfloat16 · do 2×8192×128×128 bfloat16 · dq 2×8192×128×192 bfloat16 · dv 2×8192×128×128 bfloat16 · is_causal=True · k 2×8192×128×192 bfloat16 · lse 2×128×8192 float32 · o 2×8192×128×128 bfloat16 · q 2×8192×128×192 bfloat16 · v 2×8192×128×128 bfloat16 | — | 未提交 | — | — | — |

### Kimi K2 · 共 1 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-8k-bfloat16` | dk 1×8192×64×192 bfloat16 · do 1×8192×64×128 bfloat16 · dq 1×8192×64×192 bfloat16 · dv 1×8192×64×128 bfloat16 · is_causal=True · k 1×8192×64×192 bfloat16 · lse 1×64×8192 float32 · o 1×8192×64×128 bfloat16 · q 1×8192×64×192 bfloat16 · v 1×8192×64×128 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

本阶段尚未形成经验。
