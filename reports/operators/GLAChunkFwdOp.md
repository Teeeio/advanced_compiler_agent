# GLAChunkFwdOp

[项目进度](../README.md) · [提交材料 f8089178](https://github.com/Teeeio/advanced_compiler_agent/tree/f8089178c38307ee529c58e3725aba2866418c91/operators/GLAChunkFwdOp/submission) · 2026-12-29

[![GLAChunkFwdOp · MFU 与用例覆盖](../versions/GLAChunkFwdOp/f8089178c38307ee529c58e3725aba2866418c91.svg)](../versions/GLAChunkFwdOp/f8089178c38307ee529c58e3725aba2866418c91.svg)

**自动摘录**　本轮　12-10 第二轮 GLA chunked forward 实现：grid 按设备核数… · 下一步　在官方环境验证 train-2k-float16 与 train-16k-float16 等 8 例，再按…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 8 例待验证，尚无正确性或性能结论。

**下一步**　在官方环境验证 train-2k-float16 与 train-16k-float16 等 8 例，再按 3/15/1 GiB 协议计时；确认 roofline 差距后按计划转 OpenTileIR。

**提交说明**　12-10 第二轮 GLA chunked forward 实现：grid 按设备核数、预处理/双流/输出调度与布局优化。历史开发口径 8 例 MFU events 1.314% / cont 1.446%，MBU 8.821%/9.713%（相对 12-03 基线 1.56×/1.62×）；roofline 上限 14.95%。尚未按新规范复测。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 8 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-16k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×16384×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×16384×4×64 bfloat16 · o 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · scale=0.125 · v 2×16384×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-16k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×16384×4×64 float16 · initial_state 2×4×64×64 float32 · k 2×16384×4×64 float16 · o 2×16384×4×64 float16 · q 2×16384×4×64 float16 · scale=0.125 · v 2×16384×4×64 float16 | — | 未提交 | — | — | — |
| `train-2k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×2048×4×64 bfloat16 · k 2×2048×4×64 bfloat16 · o 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · scale=0.125 · v 2×2048×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-2k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×2048×4×64 float16 · k 2×2048×4×64 float16 · o 2×2048×4×64 float16 · q 2×2048×4×64 float16 · scale=0.125 · v 2×2048×4×64 float16 | — | 未提交 | — | — | — |
| `train-4k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×4096×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×4096×4×64 bfloat16 · o 2×4096×4×64 bfloat16 · q 2×4096×4×64 bfloat16 · scale=0.125 · v 2×4096×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-4k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×4096×4×64 float16 · initial_state 2×4×64×64 float32 · k 2×4096×4×64 float16 · o 2×4096×4×64 float16 · q 2×4096×4×64 float16 · scale=0.125 · v 2×4096×4×64 float16 | — | 未提交 | — | — | — |
| `train-8k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×8192×4×64 bfloat16 · k 2×8192×4×64 bfloat16 · o 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · scale=0.125 · v 2×8192×4×64 bfloat16 | — | 未提交 | — | — | — |
| `train-8k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×8192×4×64 float16 · k 2×8192×4×64 float16 · o 2×8192×4×64 float16 · q 2×8192×4×64 float16 · scale=0.125 · v 2×8192×4×64 float16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`GLAChunkFwdOp` 为 GLA chunked forward（gate cumsum 预处理 → summary+scan / scores 双流 → output）。12-10 第二轮主要改动：① 五个 kernel 的 grid 由硬编码 `min(64,jobs)`/32 改为按设备核数（preprocessing/scores/scores_fix 用 56 Vector，output 用 28 Cube），消除多波与核闲置（preprocessing 16k 阶段 552.8→331.3 µs，output 104.0→64.2 µs）；② A/B 输出逐位不变的纯布局/调度改动（双流组织、任务切分与流水重叠等，见 12-10 优化记录），8 例同进程交错 A/B 几何平均 1.56×。

### 实测结果

历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s，bench5，卡 1，12-10）：8 例平均 MFU events **1.314%** / cont **1.446%**，MBU events **8.821%** / cont **9.713%**；对照 12-03 基线 0.833%/0.891% MFU、5.592%/5.982% MBU，提升 1.58×/1.62×。代表用例 `train-16k-float16` events 1240.5→762.6 µs（1.63×），`train-2k-float16` 192.8→132.5 µs（1.46×）。正确性：pytest `test_gla_fwd` 15 passed，bench 8/8 verified，A/B 输出 maxdiff 0.0。manifest roofline 上限 14.95%（AI≈28.26 FLOP/B），当前约为上限 8.2%。

### 局限与回退

- 当前 MFU 仍为 roofline 上限的约 8–10%，距 80% 目标很远；输入规模越小受 launch/同步地板影响越大。
- 无独立回退路径；调度/布局改动输出逐位一致，保留 12-03 版本作对照。
- 尚未按新 3/15/1 GiB 协议和环境门槛复测。

### 下一步

先跑 `train-2k-float16`、`train-16k-float16` 官方 verify + 计时确认新口径数值；若要继续优化需改算法/融合结构（例如 preprocessing 与 summary 融合），否则按路线计划转 OpenTileIR。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
