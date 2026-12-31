# MHCPostFwdOp

[项目进度](../README.md) · [提交材料 3776ccdf](https://github.com/Teeeio/advanced_compiler_agent/tree/3776ccdff338de28f58c172bcec31dacd5673296/operators/MHCPostFwdOp/submission) · 2026-12-30

[![MHCPostFwdOp · MBU 与用例覆盖](../versions/MHCPostFwdOp/3776ccdff338de28f58c172bcec31dacd5673296.svg)](../versions/MHCPostFwdOp/3776ccdff338de28f58c172bcec31dacd5673296.svg)

**自动摘录**　本轮　切换到 OpenTileIR 候选（S1）：Triton 元素级 fp32 FMA kernel… · 下一步　按官方 runner 对 hidden-1280、hidden-1920、hidden-2560…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 guoyihua · OpenTileIR

**本轮未实测**　共 3 例待验证，尚无正确性或性能结论。

**下一步**　按官方 runner 对 hidden-1280、hidden-1920、hidden-2560 复验与计时并补齐 environment.json/results.jsonl；后续确认 launch 地板并复核 BLOCK 选择，不把本地共享卡噪声当作稳定收益。

**提交说明**　切换到 OpenTileIR 候选（S1）：Triton 元素级 fp32 FMA kernel，BLOCK=512，直接计算 h_post*x_layer_out+x_res 并转回 bf16。本地开发阶段 3 例 verify 通过并完成 Stage 4 测量（约 2.7–3.9 µs，launch 地板主导，共享卡噪声明显）；尚未按新仓官方 3/15/1GiB runner 重采样本。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `hidden-1280` | h_post 1×4 float32 · x_layer_out 1×1280 bfloat16 · x_out 1×5120 bfloat16 · x_res 1×5120 bfloat16 | — | 未提交 | — | — | — |
| `hidden-1920` | h_post 2×4 float32 · x_layer_out 2×1920 bfloat16 · x_out 2×7680 bfloat16 · x_res 2×7680 bfloat16 | — | 未提交 | — | — | — |
| `hidden-2560` | h_post 4×4 float32 · x_layer_out 4×2560 bfloat16 · x_out 4×10240 bfloat16 · x_res 4×10240 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

MHCPostFwdOp 计算量很小，语义等价于逐元素 fp32 乘加：h_post[b,e]*x_layer_out[b,c]+x_res[b,e,c]，再一次舍入为 bf16。OpenTileIR 实现用三维 grid (B, n, ceil(c_x/BLOCK)) 的元素级 Triton kernel，在 fp32 中完成乘加并用 mask 保护尾列，避免显式 matmul 与 shared/UB 管理。

### 实测结果

本地开发验证 3/3 PASS（官方 verify 函数，1/1 输出检查，max_abs_err=0）。本地 Stage 4 测量：hidden-1280 3.506→2.673 µs，hidden-1920 3.058→3.393 µs（回退），hidden-2560 3.866→3.861 µs。数据为一次 msopprof Task Duration 5 次最小值，任务时长约 3–4 µs，受共享卡噪声影响很大，不构成稳定收益结论；尚未按新仓官方协议复测。

### 局限与回退

三个官方 case 数据量仅 23–184 KB，耗时主要由 launch 与调度地板决定；BLOCK=512 在 hidden-1920 上观察到回退，不能声称全量提升。本地测量为共享卡开发口径，未做官方 3/15/1GiB 采样，也未与现有 AscendNPU-IR 3.552% MBU 的新协议结果对照。

### 下一步

先用官方 runner 对 3 例 verify 与计时，确认 launch 地板和样例波动；若 BLOCK=512 在 hidden-1920 不稳定，回退到较小 BLOCK 或按 c_x 分派，保留标准为 3 例全过且耗时不低于基线。
