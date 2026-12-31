# EngramDecodeFwdOp

[项目进度](../README.md) · [提交材料 5b7e3b9d](https://github.com/Teeeio/advanced_compiler_agent/tree/5b7e3b9dc89a696fbd2b4ea30b475e0b325a1547/operators/EngramDecodeFwdOp/submission) · 2026-12-31

[![EngramDecodeFwdOp · MBU 与用例覆盖](../versions/EngramDecodeFwdOp/5b7e3b9dc89a696fbd2b4ea30b475e0b325a1547.svg)](../versions/EngramDecodeFwdOp/5b7e3b9dc89a696fbd2b4ea30b475e0b325a1547.svg)

**自动摘录**　本轮　OpenTileIR/Triton 迁移实现，官方 3/3 verify 全输出 PASS（本提交为 S2… · 下一步　按仓库协议补测三例并升级 S3；继续分析小 batch 融合与 batched kernel 分块

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S2 正确性验证 · 推进中** · 负责人 yihuace · OpenTileIR

**本轮验证**　共 3 例，正确性通过 3 例。

尚无性能实测，无法计算 3 例的平均 MBU。

**下一步**　按仓库协议补测三例并升级 S3；继续分析小 batch 融合与 batched kernel 分块。

**提交说明**　OpenTileIR/Triton 迁移实现，官方 3/3 verify 全输出 PASS（本提交为 S2 正确性证据）；本地开发口径平均 MBU 1.033%、MFU 0.016%，未按仓库 3/15/1GiB 协议采集，不宣称达标。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `serving-b1-float16` | W_K 512×256 float16 · W_V 512×256 float16 · batch=1 · conv_kernel_size=4 · conv_state 1×12×256 float16 · conv_w 4×256 float16 · d=256 · d_mem=512 · dilation=3 · e_t 1×512 float16 · eps=1e-06 · h_t 1×256 float16 · max_conv_len=12 · new_conv_state 1×12×256 float16 · rms_w_h 256 float16 · rms_w_v 256 float16 · y_t 1×256 float16 | 0.0004883 | 正确性通过 | — | — | — |
| `serving-b4-float16` | W_K 1024×512 float16 · W_V 1024×512 float16 · batch=4 · conv_kernel_size=4 · conv_state 4×20×512 float16 · conv_w 4×512 float16 · d=512 · d_mem=1024 · dilation=5 · e_t 4×1024 float16 · eps=1e-06 · h_t 4×512 float16 · max_conv_len=20 · new_conv_state 4×20×512 float16 · rms_w_h 512 float16 · rms_w_v 512 float16 · y_t 4×512 float16 | 0.001953 | 正确性通过 | — | — | — |
| `serving-b8-bfloat16` | W_K 512×256 bfloat16 · W_V 512×256 bfloat16 · batch=8 · conv_kernel_size=4 · conv_state 8×18×256 bfloat16 · conv_w 4×256 bfloat16 · d=256 · d_mem=512 · dilation=3 · e_t 8×512 bfloat16 · eps=1e-06 · h_t 8×256 bfloat16 · max_conv_len=18 · new_conv_state 8×18×256 bfloat16 · rms_w_h 256 bfloat16 · rms_w_v 256 bfloat16 · y_t 8×256 bfloat16 | 0 | 正确性通过 | — | — | — |

## 提交者的分析与经验

### EngramDecodeFwdOp · OpenTileIR 经验

### 优化原理

使用单个融合 Triton kernel 完成投影、门控、膨胀卷积与 SiLU，减少多次 launch 和中间缓冲；对 B4/B8 使用 batched 路径，B1 走单行路径。

### 实测结果

官方三例 `serving-b1-float16`、`serving-b4-float16`、`serving-b8-bfloat16` 通过 Verify 全输出检查。历史轮次在共享卡上做过融合与参数搜索，但未以仓库 3/15/1GiB 协议复测；本次仅提交 S2。

### 局限与回退

开发口径平均 MBU 约 1.0%，小 batch 受启动开销影响明显；未稳定超阈值的候选未合并，保留当前最终实现。

### 下一步

先按仓库协议完成三例性能采集并升级 S3，再针对小 batch 评估融合和分块。
