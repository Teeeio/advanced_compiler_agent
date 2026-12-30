# EngramGateConvBwdOp

[项目进度](../README.md) · [提交材料 e8f3e963](https://github.com/Teeeio/advanced_compiler_agent/tree/e8f3e963b24ef943a683332c92796dea813cc707/operators/EngramGateConvBwdOp/submission) · 2026-12-29

[![EngramGateConvBwdOp · MBU 与用例覆盖](../versions/EngramGateConvBwdOp/e8f3e963b24ef943a683332c92796dea813cc707.svg)](../versions/EngramGateConvBwdOp/e8f3e963b24ef943a683332c92796dea813cc707.svg)

**自动摘录**　本轮　S1 迁移提交：收录最佳实现快照（旧交付 EngramGateConvBwdOp r6 final… · 下一步　按新仓官方 4 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 lvpanhao · AscendNPU-IR

**本轮未实测**　共 4 例待验证，尚无正确性或性能结论。

**下一步**　按新仓官方 4 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样（含 train-s32），再按结果升级 S2/S3/S4。

**提交说明**　S1 迁移提交：收录最佳实现快照（旧交付 EngramGateConvBwdOp r6 final，_engram_gate_conv_bwd_kernel.py），路线 AscendNPU-IR；尚未在新仓 950PR 开发环境复验。

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 4 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-s128-bfloat16` | H 1×128×256 bfloat16 · M=1 · alpha 1×128 float32 · conv_w 4×256 bfloat16 · d=256 · dH 1×128×256 bfloat16 · dY 1×128×256 bfloat16 · dconv_w 4×256 float32 · dk 1×128×256 bfloat16 · drms_w_h 256 float32 · drms_w_v 256 float32 · dv 1×128×256 bfloat16 · eps=1e-06 · k 1×128×256 bfloat16 · rms_w_h 256 bfloat16 · rms_w_v 256 bfloat16 · rrms_h 1×128 float32 · rrms_k 1×128 float32 · rrms_v 1×128 float32 · seq_len=128 · v 1×128×256 bfloat16 · vhat 1×128×256 bfloat16 | — | 未提交 | — | — | — |
| `train-s32-float16` | H 1×32×256 float16 · M=1 · alpha 1×32 float32 · conv_w 4×256 float16 · d=256 · dH 1×32×256 float16 · dY 1×32×256 float16 · dconv_w 4×256 float32 · dk 1×32×256 float16 · drms_w_h 256 float32 · drms_w_v 256 float32 · dv 1×32×256 float16 · eps=1e-06 · k 1×32×256 float16 · rms_w_h 256 float16 · rms_w_v 256 float16 · rrms_h 1×32 float32 · rrms_k 1×32 float32 · rrms_v 1×32 float32 · seq_len=32 · v 1×32×256 float16 · vhat 1×32×256 float16 | — | 未提交 | — | — | — |
| `train-s64-float16` | H 2×64×512 float16 · M=2 · alpha 2×64 float32 · conv_w 4×512 float16 · d=512 · dH 2×64×512 float16 · dY 2×64×512 float16 · dconv_w 4×512 float32 · dk 2×64×512 float16 · drms_w_h 512 float32 · drms_w_v 512 float32 · dv 2×64×512 float16 · eps=1e-06 · k 2×64×512 float16 · rms_w_h 512 float16 · rms_w_v 512 float16 · rrms_h 2×64 float32 · rrms_k 2×64 float32 · rrms_v 2×64 float32 · seq_len=64 · v 2×64×512 float16 · vhat 2×64×512 float16 | — | 未提交 | — | — | — |
| `train-s96-bfloat16` | H 3×96×768 bfloat16 · M=3 · alpha 3×96 float32 · conv_w 4×768 bfloat16 · d=768 · dH 3×96×768 bfloat16 · dY 3×96×768 bfloat16 · dconv_w 4×768 float32 · dk 3×96×768 bfloat16 · drms_w_h 768 float32 · drms_w_v 768 float32 · dv 3×96×768 bfloat16 · eps=1e-06 · k 3×96×768 bfloat16 · rms_w_h 768 bfloat16 · rms_w_v 768 bfloat16 · rrms_h 3×96 float32 · rrms_k 3×96 float32 · rrms_v 3×96 float32 · seq_len=96 · v 3×96×768 bfloat16 · vhat 3×96×768 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

本阶段尚未形成经验。
