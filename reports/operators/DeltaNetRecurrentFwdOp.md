# DeltaNetRecurrentFwdOp

[项目进度](../README.md) · [提交材料 39ce2fb0](https://github.com/Teeeio/advanced_compiler_agent/tree/39ce2fb05699edc6c7b7917ce39238894dc8b6ac/operators/DeltaNetRecurrentFwdOp/submission) · 2026-12-28

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 阻塞** · 负责人 wangyikang · AscendNPU-IR

**本轮验证**　共 8 例，正确性通过 8 例。

**平均 MBU 56.756%**，距 90% 目标还差 33.244 个百分点。

已测 8 例中，3 例的 MBU 达到 90%。最低的两例依次为 `serving-b1-h8-bfloat16`（11.816%）、`serving-b1-h16-bfloat16`（21.005%）。

**当前阻塞**　大 batch 已达 91%～94%，但 b1 的 5 个小形状只有 2.8～5.2 µs 固定启动开销，8 例等权平均仅约 56.8%；AscendNPU-IR 下难以互补，等待转 OpenTileIR。

**下一步**　当前 AscendNPU-IR 下小 batch 无更大优化杠杆；转入 OpenTileIR 后优先验证单次发射/流水启动方案。

**提交说明**　8 例全部正确且已测，平均 MBU 56.756%，未达 90%。SIMD 向量化、full-head 块和流水化持久网格使大 batch 达 91%～94%，小 batch 受固定启动开销限制。

[本路线历史最佳 56.756%](https://github.com/Teeeio/advanced_compiler_agent/commit/39ce2fb05699edc6c7b7917ce39238894dc8b6ac)

## 逐例记录

用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。

### 通用场景 · 性能已测 8/8 · MBU 56.756%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `serving-b1-h16-bfloat16` | beta 1×16 bfloat16 · k 1×16×128 bfloat16 · new_state 1×16×128×128 bfloat16 · o 1×16×128 bfloat16 · q 1×16×128 bfloat16 · state 1×16×128×128 bfloat16 · v 1×16×128 bfloat16 | 0.001953 | tileops | 3.169 | 21.005% | -68.995 |
| `serving-b1-h32-bfloat16` | beta 1×32 bfloat16 · k 1×32×128 bfloat16 · new_state 1×32×128×128 bfloat16 · o 1×32×128 bfloat16 · q 1×32×128 bfloat16 · state 1×32×128×128 bfloat16 · v 1×32×128 bfloat16 | 0.001953 | tileops | 3.470 | 38.366% | -51.634 |
| `serving-b1-h48-bfloat16` | beta 1×48 bfloat16 · k 1×48×128 bfloat16 · new_state 1×48×128×128 bfloat16 · o 1×48×128 bfloat16 · q 1×48×128 bfloat16 · state 1×48×128×128 bfloat16 · v 1×48×128 bfloat16 | 0.001953 | tileops | 4.076 | 48.993% | -41.007 |
| `serving-b1-h64-bfloat16` | beta 1×64 bfloat16 · k 1×64×128 bfloat16 · new_state 1×64×128×128 bfloat16 · o 1×64×128 bfloat16 · q 1×64×128 bfloat16 · state 1×64×128×128 bfloat16 · v 1×64×128 bfloat16 | 0.001953 | tileops | 4.870 | 54.670% | -35.330 |
| `serving-b1-h8-bfloat16` | beta 1×8 bfloat16 · k 1×8×128 bfloat16 · new_state 1×8×128×128 bfloat16 · o 1×8×128 bfloat16 · q 1×8×128 bfloat16 · state 1×8×128×128 bfloat16 · v 1×8×128 bfloat16 | 0.001953 | tileops | 2.817 | 11.816% | -78.184 |
| `serving-b8-h32-bfloat16` | beta 8×32 bfloat16 · k 8×32×128 bfloat16 · new_state 8×32×128×128 bfloat16 · o 8×32×128 bfloat16 · q 8×32×128 bfloat16 · state 8×32×128×128 bfloat16 · v 8×32×128 bfloat16 | 0.001953 | tileops | 11.495 | 92.652% | +2.652 |
| `serving-b8-h48-bfloat16` | beta 8×48 bfloat16 · k 8×48×128 bfloat16 · new_state 8×48×128×128 bfloat16 · o 8×48×128 bfloat16 · q 8×48×128 bfloat16 · state 8×48×128×128 bfloat16 · v 8×48×128 bfloat16 | 0.001953 | tileops | 16.993 | 94.009% | +4.009 |
| `serving-b8-h64-bfloat16` | beta 8×64 bfloat16 · k 8×64×128 bfloat16 · new_state 8×64×128×128 bfloat16 · o 8×64×128 bfloat16 · q 8×64×128 bfloat16 · state 8×64×128×128 bfloat16 · v 8×64×128 bfloat16 | 0.001953 | tileops | 23.016 | 92.542% | +2.542 |

## 提交者的分析与经验

### 优化原理

DeltaNetRecurrent 是逐 timestep 的递推更新，原路径在解码时 kernel 启动和状态搬运开销较高。候选在 `deltanet_decode.py` 中使用 SIMD 向量化：将 q/k 准备移入 SIMD 并共享完整 head 的两半，按 head 数在 half-head 与 full-head 块之间选择（half grid 超过向量核时改 full-head），用向量 FMA 完成状态收缩和更新；对 57～127 个 head 的形状改用流水线持久化网格，减少多个 head 任务的启动与同步暴露。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `environment.json` 同一环境和 `development-only-unlocked` 口径（预热 3 次、1 GiB 刷洗、15 个 profiler 样本、FFTS 设备忙碌时间并集）复测全部 8 个官方用例：8/8 正确性通过，两个输出均检查。8 例等权平均 MBU 为 **56.756%**，平均逐例耗时 8.74 µs，未达 90% 目标。

代表性结果：`serving-b8-h64-bfloat16` 23.02 µs / MBU 92.54%，`serving-b8-h32-bfloat16` 11.49 µs / MBU 92.65%，`serving-b1-h8-bfloat16` 2.82 µs / MBU 11.82%，`serving-b1-h64-bfloat16` 4.87 µs / MBU 54.67%。与正式基线 9.70% 同口径 3+3 A/B 相比，8 例平均 MBU 9.70%→56.66%，平均延迟 53.15→8.75 µs（约 8.4× 加速）；其中大 batch 已达到 91.4%～94.4%。

### 局限与回退

大 batch 三例已贴近带宽上限（91%～94%），但 b1 的 5 个小形状只有 2.8～5.2 µs，声明字节少、固定启动与流水等待占主导，把 8 例等权平均拉低到 56.7%。此前尝试的其它单 launch、三内核、映射和调度方案均未再获得收益；在当前 AscendNPU-IR 工具链下缺少接近平均 90% 的结构性方案。计时未锁频，宿主机独占情况未核实；候选分支保留 34d5bea9 提交作为可回退版本。

### 下一步

保持 34d5bea9 候选，不再对小 batch 做微调；准备转 OpenTileIR，重点验证能否把多 head 小批量融合成单次发射或降低持久化流水启动开销。
