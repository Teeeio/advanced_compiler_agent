## 优化原理

SSDChunkCouplingFwdOp 对每个 `(b, chunk, group)` 计算因果下三角 `tril(C @ B^T)`，是访存型算子：契约下界为每面板读 C/B 各 64 KB、写完整输出 128 KB（共 256 KB，1:1 读写），不能靠减字节再提带宽，只能从读放大、AIV epilogue 反压与 store 粒度回收时间。

- 结构层（perf10–perf12）：按 `(batch, chunk, group)` 整面板把 C/B 一次载入 L1（读放大从 1.5× 降到 1.0×）；两条 L0C 累加器交替，让下一 tile 的 GEMM 与上一 tile 的 AIV epilogue 重叠；严格下三角 tile 由 Cube fixpipe 直接写回，严格上三角写精确零，对角保留 `T.if_then_else` 精确掩码（避免 `nan * 0`）。三条路径：row_panel（780m，16 面板）、half_panel（2p7b，32 面板拆 64 任务平衡装箱）、persistent（grouped，288 面板固定 28 块 round-robin 任务循环）。
- perf13（grouped persistent 定向）：把 persistent 的 4 个角块掩码 epilogue 从 `T.SimtVF(threads=128)` 迁到复用 `_corner_epilogue_simd`（64-lane SimdVF，解除 AIV VF 经 `l0c2ub` FIX→V `intra_wait` 对 AIC fixpipe 的反压），per-pipe `aiv_vec` 20.8→5.0 µs；再叠加局部 `zh=16` 把零写回 store 指令从 16 条/任务降到 8 条（循环 trip 4/4/8→2/2/4，burst 行 8→16）。
- perf17（当前候选）：仅给 row_panel / persistent 的 C、B GM→L1 `T.copy` 与 half_panel 的 C（`NOTALLOC_KEEP`）B（`NORMAL_PREF`）增加 `l2_cache_ctrl`；不改计算、掩码、零填充、写回与网格，归一化 `asc_load_l2_cache_mode` 后生成源码与基线逐字节相同。L2 策略是独立于 tile/结构优化的低成本维度。

## 实测结果

以下为 perf17 开发口径（`msopprof` 同窗口交错 A/B，未锁频；780m/2p7b 9 轮、grouped 5 轮）结果，**不是官方 3/15 锁频协议**：

| case | base 中位 µs / MBU | l2 中位 µs / MBU | 按规则「每例全部采样算术平均耗时」重算 |
|---|---:|---:|---:|
| `mamba2-780m-float16` | 5.164 / 50.76% | 5.051 / 51.90% | 均值 5.0373 µs → 52.04% |
| `mamba2-2p7b-bfloat16` | 7.387 / 70.97% | 7.162 / 73.20% | 均值 7.2174 µs → 72.64% |
| `mamba2-grouped-prefill-float16` | 35.515 / 132.86% | 28.359 / 166.39% | 均值 28.3276 µs → 166.57% |

三例等权算术平均 MBU：base 84.86% → l2 **97.16%**（中位口径）/ **97.09%**（均值口径），≥ 90% 目标；平均耗时 16.022 → 13.524 µs（−15.6%）。perf13 时期三次生产 msprof 报告（旧部署件 `256677b3…`）为 grouped 38.616→35.192 µs（−8.87%）、三例平均 MBU 85.51%。

perf13 三次生产报告 `20261217_070307` / `070413` / `070519` 均 `status=passed`、`invalid=0`，正确性 8/8；精度 `rel_err` 最差 0.000977（阈值 0.01）；perf17 候选 `--level all` 通过（L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`）。实测环境：Ascend950PR_9579、CANN 9.2.1、Python 3.12.16、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15。

## 局限与回退

- 逐例达标：仅 grouped（166%）过 90%；`mamba2-780m-float16`（~52%，16 面板少于 28 核）与 `mamba2-2p7b-bfloat16`（~73%，32 面板重块装箱下界）单例未达，整算子达标依赖三例等权平均。grouped MBU >100% 源于名义 1.6 TB/s 分母与 1:1 混合读写峰值（本机约 2.0–2.15 TB/s）口径差，非缺陷。
- 协议差距：perf17 现有样本为 9/9/5 个（不足官方 15 次独立采样），计时为 msopprof kernel `Task Duration`，未锁频、无 1 GiB flush；官方 `mean_device_busy_union_ms` 3/15 锁频记录尚未采集。GPU 参考对照因无 GPU 机器未做。
- 失败/回退轮：perf8/9/14/15/16 无提升轮未采纳；P1 局部 `zh=16` 单独对 base 中性（+0.01%），叠加 P0 后才有效；persistent 任务循环 L1 双槽/静态展开因跨核 flag 槽耗尽风险未尝试；`TileOPs-ascend950` 落点未同步替换为 perf_opt 版。
- 环境阻断：本机 CANN 9.2.1 / Python 3.12.16 与团队仓 `check.py` 冻结环境（CANN 9.2.0 / Python 3.12.9）不符，且无 `/site/ascend950-clocks.json` 与 `/dev/davinci0` guard 配置，无法产出官方 3/15 锁频 `measured` 记录。

## 下一步

- 在符合冻结环境（CANN 9.2.0、Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15）并具备 `clock-config` 与 host guard 的机器上，按官方 3/15 锁频协议重跑 `mamba2-780m-float16`、`mamba2-2p7b-bfloat16`、`mamba2-grouped-prefill-float16` 三例，用官方 runner 生成 `environment.json` 与 `results.jsonl` 后升级 S3/S4。
- 或由维护者确认 `check.py` 环境门槛是否更新到本批次实际版本（CANN 9.2.1 / Python 3.12.16），并给出站点 `clock-config` 与 guard 适配方案；按真实重测结果填写，不沿用旧样本拼接。
- 补齐 perf17 对应的正式 8/8 回归、三次生产 msprof 复测与 GPU 对照（需 GPU 机器）。
