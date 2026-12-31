# MHCPreFwdOp

[项目进度](../README.md) · [提交材料 8b9c3968](https://github.com/Teeeio/advanced_compiler_agent/tree/8b9c39681d32bbffeb9eeafc277468eac9e4a16f/operators/MHCPreFwdOp/submission) · 2026-12-29

[![MHCPreFwdOp · MBU 与用例覆盖](../versions/MHCPreFwdOp/8b9c39681d32bbffeb9eeafc277468eac9e4a16f.svg)](../versions/MHCPreFwdOp/8b9c39681d32bbffeb9eeafc277468eac9e4a16f.svg)

**自动摘录**　本轮　11-24 版 MHC pre 实现：split-K 向量优化后把投影换成 Cube（512 宽切片），3 例… · 下一步　在官方环境验证 hidden-1280、hidden-1920、hidden-2560 三例并做…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 3 例待验证，尚无正确性或性能结论。

**下一步**　在官方环境验证 hidden-1280、hidden-1920、hidden-2560 三例并做 3/15/1 GiB 计时；确认 launch 地板后按路线切换计划转 OpenTileIR。

**提交说明**　11-24 版 MHC pre 实现：split-K 向量优化后把投影换成 Cube（512 宽切片），3 例 device 9.47/11.84/15.22 µs。历史开发口径 MBU events 0.961% / cont 1.043%，MFU 约 0.0075%/0.0078%（旧峰值）；受 ~7 µs launch 地板主导。尚未按新规范复测。

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 3 例 · 暂无性能实测

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `hidden-1280` | alpha_post=1.0 · alpha_pre=1.0 · alpha_res=1.0 · b 24 float32 · h_post 1×4 float32 · phi 5120×24 float32 · sinkhorn_eps=0.02 · sinkhorn_repeat=1 · x 1×5120 bfloat16 · x_layer 1×1280 bfloat16 · x_res 1×5120 bfloat16 | — | 未提交 | — | — | — |
| `hidden-1920` | alpha_post=1.0 · alpha_pre=1.0 · alpha_res=1.0 · b 24 float32 · h_post 2×4 float32 · phi 7680×24 float32 · sinkhorn_eps=0.02 · sinkhorn_repeat=1 · x 2×7680 bfloat16 · x_layer 2×1920 bfloat16 · x_res 2×7680 bfloat16 | — | 未提交 | — | — | — |
| `hidden-2560` | alpha_post=1.0 · alpha_pre=1.0 · alpha_res=1.0 · b 24 float32 · h_post 4×4 float32 · phi 10240×24 float32 · sinkhorn_eps=0.02 · sinkhorn_repeat=1 · x 4×10240 bfloat16 · x_layer 4×2560 bfloat16 · x_res 4×10240 bfloat16 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`MHCPreFwdOp` 是小规模 M HC pre 计算（3 例 hidden-1280/1920/2560）。当前 11-24 版在 split-K 向量版基础上重写：投影段改用 Cube GEMM 让硬件完成归约，并逐步加宽分片到 512（Cube 256→512 切片），减少 launch/同步与向量扫描；向量段采用更窄的 SIMT 线程配置（threads≤256，规避 threads≥512 在 950PR 上的错误结果），最终 device 时间 9.47/11.84/15.22 µs。

### 实测结果

历史开发口径（CANN profiler `Task Duration`，每例 20 采样中位数 × 3 profiler 窗口，旧峰值 299.27 TOp/s / 1.586 TB/s，11-24，卡 2/6）：三例 device **9.47 / 11.84 / 15.22 µs**，MFU **0.0104% / 0.0251% / 0.0522%**，MBU events **0.961%** / cont **1.043%**。对照：11-23 split-K 版 25.91/29.86/50.40 µs，上午向量调优 13.30/18.80/29.05 µs，Cube 版逐轮再降至最终值；相对 v1 功能版 578.6/908.0/1215.5 µs 累计 61×/77×/80×。正确性：`pytest tests/ops/test_mhc.py -k pre` 4 passed，Runner.compare 通过。

### 局限与回退

- 算子工作量极小（launch 地板 ~7 µs 占比大），设备时间已接近 launch 主导；manifest roofline 上限仅 0.014–0.113% MFU，90% 无物理意义，属豁免评估对象。
- 阴影教训：`T.SimtVF(threads>=512)` 在该 kernel 上可编译运行但结果错误，曾产生虚假提速，已全部作废并限制 threads≤256。
- 未按新 3/15/1 GiB 协议复测；官方 3 例的输入形状需从冻结清单核对。

### 下一步

对 `hidden-1280`、`hidden-1920`、`hidden-2560` 跑官方 verify + 计时确认新口径；评估是否值得尝试单 kernel 融合以去除 launch 地板，否则按计划转 OpenTileIR。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
