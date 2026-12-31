# GLAChunkFwdOp

[项目进度](../README.md) · [提交材料 c45f5184](https://github.com/Teeeio/advanced_compiler_agent/tree/c45f51846d6ef5f8ef342d9ead9ff191196712ca/operators/GLAChunkFwdOp/submission) · 2026-12-31

[![GLAChunkFwdOp · MFU 与用例覆盖](../versions/GLAChunkFwdOp/c45f51846d6ef5f8ef342d9ead9ff191196712ca.svg)](../versions/GLAChunkFwdOp/c45f51846d6ef5f8ef342d9ead9ff191196712ca.svg)

**自动摘录**　本轮　AscendNPU-IR 12-10 chunked GLA 实现移植到当前 TileOps-ascend950… · 下一步　MFU 远低于 80% 目标：继续改算法/融合结构（preprocessing 与 summary…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 待技术复核** · 负责人 duanyingjun · AscendNPU-IR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MFU 1.106%**，距 80% 目标还差 78.894 个百分点。

已测 8 例中，0 例的 MFU 达到 80%。最低的两例依次为 `train-2k-float16`（0.947%）、`train-2k-bfloat16`（0.950%）。

**下一步**　MFU 远低于 80% 目标：继续改算法/融合结构（preprocessing 与 summary 融合等）或按路线计划转 OpenTileIR；等锁频窗口复测。

**提交说明**　AscendNPU-IR 12-10 chunked GLA 实现移植到当前 TileOps-ascend950 API（kernels 命名空间、输出 (o, final_state)、h 存 _h_out，补齐 gla_chunked.py）：按核数 grid、预处理/双流/scores/output 调度。官方 950PR 开发环境（py3.12.9/torch2.13.0+cpu/torch_npu2.13.0.rc1/TileLang0.1.15，3/15/1GiB，未锁频）全部 example verify（2/2 输出 exact）。 实测 8/8 例，MFU 等权均值 1.11%（目标 80%）。

[本路线历史最佳 1.106%](https://github.com/Teeeio/advanced_compiler_agent/commit/c45f51846d6ef5f8ef342d9ead9ff191196712ca)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 8/8 · MFU 1.106%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `train-16k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×16384×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×16384×4×64 bfloat16 · o 2×16384×4×64 bfloat16 · q 2×16384×4×64 bfloat16 · scale=0.125 · v 2×16384×4×64 bfloat16 | 0.0001541 | ascend | 733.775 | 1.199% | -78.801 |
| `train-16k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×16384×4×64 float16 · initial_state 2×4×64×64 float32 · k 2×16384×4×64 float16 · o 2×16384×4×64 float16 · q 2×16384×4×64 float16 · scale=0.125 · v 2×16384×4×64 float16 | 2.288e-05 | ascend | 735.891 | 1.196% | -78.804 |
| `train-2k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×2048×4×64 bfloat16 · k 2×2048×4×64 bfloat16 · o 2×2048×4×64 bfloat16 · q 2×2048×4×64 bfloat16 · scale=0.125 · v 2×2048×4×64 bfloat16 | 0.0001458 | ascend | 115.810 | 0.950% | -79.050 |
| `train-2k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×2048×4×64 float16 · k 2×2048×4×64 float16 · o 2×2048×4×64 float16 · q 2×2048×4×64 float16 · scale=0.125 · v 2×2048×4×64 float16 | 1.48e-05 | ascend | 116.092 | 0.947% | -79.053 |
| `train-4k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×4096×4×64 bfloat16 · initial_state 2×4×64×64 float32 · k 2×4096×4×64 bfloat16 · o 2×4096×4×64 bfloat16 · q 2×4096×4×64 bfloat16 · scale=0.125 · v 2×4096×4×64 bfloat16 | 0.0001245 | ascend | 203.008 | 1.084% | -78.916 |
| `train-4k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×4096×4×64 float16 · initial_state 2×4×64×64 float32 · k 2×4096×4×64 float16 · o 2×4096×4×64 float16 · q 2×4096×4×64 float16 · scale=0.125 · v 2×4096×4×64 float16 | 2.145e-05 | ascend | 205.630 | 1.070% | -78.930 |
| `train-8k-bfloat16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×8192×4×64 bfloat16 · k 2×8192×4×64 bfloat16 · o 2×8192×4×64 bfloat16 · q 2×8192×4×64 bfloat16 · scale=0.125 · v 2×8192×4×64 bfloat16 | 0.0001895 | ascend | 364.057 | 1.209% | -78.791 |
| `train-8k-float16` | chunk_size=64 · final_state 2×4×64×64 float32 · g 2×8192×4×64 float16 · k 2×8192×4×64 float16 · o 2×8192×4×64 float16 · q 2×8192×4×64 float16 · scale=0.125 · v 2×8192×4×64 float16 | 2.266e-05 | ascend | 367.756 | 1.196% | -78.804 |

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
