# EngramDecodeFwdOp

[项目进度](../README.md) · [提交材料 4ed762dc](https://github.com/Teeeio/advanced_compiler_agent/tree/4ed762dc2cf2eac27f50939fbc682d94cd4e73d1/operators/EngramDecodeFwdOp/submission) · 2026-12-29

[![EngramDecodeFwdOp · MBU 与用例覆盖](../versions/EngramDecodeFwdOp/4ed762dc2cf2eac27f50939fbc682d94cd4e73d1.svg)](../versions/EngramDecodeFwdOp/4ed762dc2cf2eac27f50939fbc682d94cd4e73d1.svg)

**自动摘录**　本轮　S1 迁移提交：收录最佳实现快照（旧交付 EngramDecodeFwdOp… · 下一步　按新仓官方 3 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 lvpanhao · AscendNPU-IR

**本轮未实测**　共 3 例待验证，尚无正确性或性能结论。

**下一步**　按新仓官方 3 例核对实现加载与注册，在 CANN 9.2.0 + Python 3.12.9 环境跑 Verify 和 3/15 采样，再按结果升级 S2/S3/S4。

**提交说明**　S1 迁移提交：收录最佳实现快照（旧交付 EngramDecodeFwdOp final-adaptive-shift，EngramDecodeFwdOp.py），路线 AscendNPU-IR；尚未在新仓 950PR 开发环境复验。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `serving-b1-float16` | W_K 512×256 float16 · W_V 512×256 float16 · batch=1 · conv_kernel_size=4 · conv_state 1×12×256 float16 · conv_w 4×256 float16 · d=256 · d_mem=512 · dilation=3 · e_t 1×512 float16 · eps=1e-06 · h_t 1×256 float16 · max_conv_len=12 · new_conv_state 1×12×256 float16 · rms_w_h 256 float16 · rms_w_v 256 float16 · y_t 1×256 float16 | — | 未提交 | — | — | — |
| `serving-b4-float16` | W_K 1024×512 float16 · W_V 1024×512 float16 · batch=4 · conv_kernel_size=4 · conv_state 4×20×512 float16 · conv_w 4×512 float16 · d=512 · d_mem=1024 · dilation=5 · e_t 4×1024 float16 · eps=1e-06 · h_t 4×512 float16 · max_conv_len=20 · new_conv_state 4×20×512 float16 · rms_w_h 512 float16 · rms_w_v 512 float16 · y_t 4×512 float16 | — | 未提交 | — | — | — |
| `serving-b8-bfloat16` | W_K 512×256 bfloat16 · W_V 512×256 bfloat16 · batch=8 · conv_kernel_size=4 · conv_state 8×18×256 bfloat16 · conv_w 4×256 bfloat16 · d=256 · d_mem=512 · dilation=3 · e_t 8×512 bfloat16 · eps=1e-06 · h_t 8×256 bfloat16 · max_conv_len=18 · new_conv_state 8×18×256 bfloat16 · rms_w_h 256 bfloat16 · rms_w_v 256 bfloat16 · y_t 8×256 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

本阶段尚未形成经验。
