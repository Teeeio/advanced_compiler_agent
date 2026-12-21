# SSDChunkCouplingFwdOp — perf15 探针证据汇总

本文件是 `examples/ssd_chunk_coupling_perf15/perf_opt/` 的证据快照，数据来源：

- `perf_records.jsonl`（18 行）
- `profiles/*.json` 与对应 raw profile 目录（`PipeUtilization.csv` 等）
- `profiles/codegen/all/report.json`（`codegen_check.py` 输出，三路径生成码 sha 与计数）
- `logs/` 下的采集 stdout 与精度门日志
- 冻结基线：`deployed_baseline.py`（sha256 `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e`）
- 部署件未改：`examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` sha256 同为 `256677b3…`

---

## 1. `perf_records.jsonl`（18 行）与配对方向、噪声带

### 1.1 18 行原始记录

| 窗口 | 候选 | workload | 中位 (µs) | samples (µs) |
|---|---|---|---:|---|
| wl1_probes14 | baseline-256677b3 | mamba2-780m-float16 | 5.261 | [5.099, 5.261, 5.329] |
| wl1_probes14 | probe1-row-zh16 | mamba2-780m-float16 | 5.197 | [5.194, 5.197, 5.212] |
| wl1_probes14 | probe4-780m-28block-halfband | mamba2-780m-float16 | 5.437 | [4.796, 5.479, 5.437] |
| wl23_probes235 | baseline-256677b3 | mamba2-grouped-prefill-float16 | 35.162 | [35.162, 34.516, 39.826] |
| wl23_probes235 | baseline-256677b3 | mamba2-2p7b-bfloat16 | 6.680 | [6.680, 6.606, 7.382] |
| wl23_probes235 | probe2-persist-zh32 | mamba2-grouped-prefill-float16 | 35.621 | [36.266, 34.571, 35.621] |
| wl23_probes235 | probe2-persist-zh32 | mamba2-2p7b-bfloat16 | 7.298 | [7.707, 7.298, 7.058] |
| wl23_probes235 | probe5-persist-l1-double-slot | mamba2-grouped-prefill-float16 | 35.412 | [35.412, 36.164, 35.358] |
| wl23_probes235 | probe5-persist-l1-double-slot | mamba2-2p7b-bfloat16 | 7.040 | [7.302, 6.902, 7.040] |
| wl23_probes235 | probe3b-half-light-l1-slots | mamba2-grouped-prefill-float16 | 35.810 | [35.810, 34.713, 38.277] |
| wl23_probes235 | probe3b-half-light-l1-slots | mamba2-2p7b-bfloat16 | 7.782 | [7.945, 7.752, 7.782] |
| wl2_probes3b_r7 | baseline-256677b3 | mamba2-2p7b-bfloat16 | 7.103 | [7.105, 7.502, 6.896, 6.709, 6.699, 7.226, 7.103] |
| wl2_probes3b_r7 | probe3b-half-light-l1-slots | mamba2-2p7b-bfloat16 | 7.660 | [7.499, 7.877, 7.660, 7.678, 7.192, 7.325, 7.994] |
| wl2_probes3b_r7 | probe2-persist-zh32（同码对照） | mamba2-2p7b-bfloat16 | 6.904 | [6.729, 6.839, 6.904, 7.077, 6.824, 6.921, 6.911] |
| wl3_probes25_r5 | baseline-256677b3 | mamba2-grouped-prefill-float16 | 34.517 | [35.184, 34.453, 34.517, 34.031, 35.067] |
| wl3_probes25_r5 | probe2-persist-zh32 | mamba2-grouped-prefill-float16 | 35.065 | [35.065, 34.622, 35.678, 35.699, 34.471] |
| wl3_probes25_r5 | probe5-persist-l1-double-slot | mamba2-grouped-prefill-float16 | 35.174 | [34.705, 34.912, 35.174, 35.272, 36.338] |
| wl3_probes25_r5 | probe3b-half-light-l1-slots（同码对照） | mamba2-grouped-prefill-float16 | 35.094 | [35.968, 35.094, 34.236, 35.003, 35.279] |

### 1.2 配对方向核对

| 窗口 / workload | 候选 | 中位 Δ | 更快轮数 | 更慢轮数 | 核对 |
|---|---|---:|---:|---:|---|
| wl1 780m（3 轮） | P1 | **−1.22%** | 2/3 | 1/3 | 未达 ≥3% 采纳门槛；落在 1%–3% 带，记为可组合候选 |
| wl1 780m（3 轮） | P4 | **+3.35%** | 1/3 | 2/3 | 变慢且同向 2/3 |
| wl23 grouped（3 轮） | P2 | +1.31% | 1/3 | 2/3 | 变慢/噪声 |
| wl23 grouped（3 轮） | P5 | +0.71% | 1/3 | 2/3 | 变慢/噪声 |
| wl23 grouped（3 轮） | P3b（同码对照） | +1.84% | 1/3 | 2/3 | 噪声对照 |
| wl23 2p7b（3 轮） | P2（同码对照） | +9.25% | 1/3 | 2/3 | 3 轮窗口噪声大 |
| wl23 2p7b（3 轮） | P5（同码对照） | +5.39% | 1/3 | 2/3 | 3 轮窗口噪声大 |
| wl23 2p7b（3 轮） | P3b | +16.50% | 0/3 | 3/3 | 方向一致变慢 |
| wl2 2p7b（7 轮） | P3b | **+7.84%** | 0/7 | 7/7 | 超出噪声带，明确回退 |
| wl2 2p7b（7 轮） | P2（同码对照） | −2.80% | 4/7 | 3/7 | 同码臂间残余噪声约 ±2.8% |
| wl3 grouped（5 轮） | P2 | +1.59% | 2/5 | 3/5 | 变慢/噪声 |
| wl3 grouped（5 轮） | P5 | +1.90% | 1/5 | 4/5 | 变慢/噪声 |
| wl3 grouped（5 轮） | P3b（同码对照） | +1.67% | 1/5 | 4/5 | 对照噪声约 ±2% |

### 1.3 噪声带结论

- **grouped**：P3b 在 grouped 上与 base 生成码完全相同，两窗口分别 **+1.84% / +1.67%**；P2、P5 的偏差与它同量级，真实噪声带约 **±2%**，P2/P5 无任何可辨识收益。
- **2p7b**：3 轮窗口内三臂同码对照漂移达 **+5.4%～+9.3%**（6–8 µs 双峰特性），故补做 7 轮窗口；7 轮同码对照 P2 为 −2.80%（4/7 快、3/7 慢），噪声带约 ±2.8%；P3b 为 **+7.84%、0/7 更快**，明确落在噪声带外，判定真实回退。
- **780m**：3 轮窗口唯一正收益 P1 −1.22%（2/3 更快），未过 3% 门；按规则保留为可组合候选，不采纳。

---

## 2. `profiles/` 中 base 与 P1、P3b、P5 的 pipe 时间汇总

以下为同窗口 `PipeUtilization.csv` 各块数值在轮次上的中位（单位 µs）。`aic mean/max` 为各 block `aic_time(us)` 的均值和最大值；`aiv mean/max` 类似；其余为均值列的中位。

### 2.1 780m · wl1_probes14（3 轮）—— base vs P1

| arm | n | aic mean | aic max | aic_mte2 | aic_fix | aic_mte1 | cube | aiv mean | aiv max | aiv_vec | aiv_scalar | aiv_mte3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 3 | 3.563 | 3.990 | 2.212 | 0.916 | 0.827 | 0.776 | 3.982 | 4.484 | 0.487 | 0.633 | 1.154 |
| **p1** | 3 | 3.499 | 3.959 | 2.169 | 0.897 | 0.825 | 0.776 | 3.925 | 4.450 | 0.528 | 0.679 | 1.148 |
| p4（参考） | 3 | 3.054 | 4.530 | 1.438 | 0.573 | 0.475 | 0.443 | 3.450 | 4.715 | 0.278 | 0.850 | 0.739 |

机制判读：P1 `zh=16` 使 row_panel 零写回循环 trip 4/4/8→2/2/4（已核对生成码），`aiv_mte3 1.154→1.148`（store 指令减少）；代价是 `aiv_vec 0.487→0.528`（零填充 SIMT 字节 2×）与 `aiv_scalar 0.633→0.679`，总体基本抵消，仅剩 aic_mte2 −0.043 的弱信号，符合 −1.22% 的弱收益判读。P4 的均值下降但 **max 上升**（aic max 3.990→4.530、aiv max 4.484→4.715），重块成为新尾块，与 +3.35% 一致。

### 2.2 2p7b · wl2_probes3b_r7（7 轮）—— base vs P3b（含 P2 同码对照）

| arm | n | aic mean | aic max | aic_mte2 | aic_fix | aic_mte1 | cube | aiv mean | aiv max | aiv_vec | aiv_scalar | aiv_mte3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 7 | 5.115 | 6.128 | 2.611 | 1.371 | 1.018 | 0.887 | 5.435 | 6.375 | 0.601 | 1.094 | 1.592 |
| **p3b** | 7 | 5.664 | 6.672 | 2.726 | 1.200 | 0.853 | 0.887 | 5.963 | 6.929 | 0.601 | 1.074 | 1.405 |
| p2（同码对照） | 7 | 5.107 | 5.815 | 2.685 | 1.364 | 1.026 | 0.887 | 5.467 | 6.063 | 0.601 | 1.098 | 1.589 |

机制判读：同码对照 p2 与 base 的 pipe 几乎完全重合（aic 5.107 vs 5.115，aiv 5.467 vs 5.435），证明 P3b 的差异来自代码。P3b 单项 `fix 1.371→1.200`、`mte1 1.018→0.853`、`mte3 1.592→1.405` 均下降，但 **aic/aiv mean 与 max 同时上升**（aiv max 6.375→6.929）；生成码显示两个 light 任务的 5–6 条 `asc_copy_gm2l1` 全部 hoist 到 light 循环之前，并插入 `asc_sync_notify/wait(PIPE_MTE2, PIPE_MTE1, 0)`，把载入串行到计算前，丢失“任务1 载入与任务0 计算重叠”；同时 `asc_copy_gm2l1` 调用点 11→14（codegen_check 的 `gm2l1` 计数含 `nd2nz`，22→28）、循环内重复计算 `condval` 分支。与 +7.84% 的实测一致。

### 2.3 grouped · wl3_probes25_r5（5 轮）—— base vs P5（含 P3b 同码对照）

| arm | n | aic mean | aic max | aic_mte2 | aic_fix | aic_mte1 | cube | aiv mean | aiv max | aiv_vec | aiv_scalar | aiv_mte3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5 | 32.342 | 34.135 | 28.900 | 27.093 | 8.308 | 7.979 | 32.473 | 33.781 | 5.428 | 2.695 | 27.641 |
| **p5** | 5 | 33.104 | 34.319 | 29.798 | 28.044 | 8.300 | 7.979 | 33.343 | 34.481 | 5.428 | 2.700 | 28.441 |
| p3b（同码对照） | 5 | 32.347 | 34.109 | 29.298 | 27.746 | 8.342 | 7.979 | 32.719 | 34.382 | 5.428 | 2.554 | 27.958 |
| p2（参考） | 5 | 32.661 | 34.024 | 29.583 | 27.070 | 8.347 | 7.979 | 32.824 | 34.357 | 6.249 | 2.223 | 28.248 |

机制判读：P5 的 `vec 5.428` 与 base 相同（未改零填充），但 `aic 32.342→33.104`、`mte2 28.900→29.798`、`fix 27.093→28.044`、`aiv 32.473→33.343`、`mte3 27.641→28.441` 全线略升；说明 L1 双槽 + `T.Pipelined` 在带宽贴顶的 grouped 上没有把载入提前转化为重叠收益，反而略增调度/同步开销（sync_notify/wait 59→63）。与 5 轮中位 +1.90% 一致，**无收益不采纳**。

---

## 3. `codegen_check.py` 输出（三路径生成码 sha 与计数）

来源：`profiles/codegen/all/report.json`（对每个候选按每个 tune 几何分别调用 path-specific 工厂取 `get_kernel_source()`）。

### 3.1 三路径生成码 sha

| arm | row_panel (780m 几何) | persistent (grouped 几何) | half_panel (2p7b 几何) |
|---|---|---|---|
| base | `53d4d7107d2cead5…` | `636251fc29a62e37…` | `bd0b7d35aca2ae5b…` |
| p1 | **`7b947c06dc9ec598…`** | `636251fc29a62e37…` | `bd0b7d35aca2ae5b…` |
| p2 | `53d4d7107d2cead5…` | **`138e80183ca38510…`** | `bd0b7d35aca2ae5b…` |
| p3b | `53d4d7107d2cead5…` | `636251fc29a62e37…` | **`f1843836f9178256…`** |
| p4 | **`744fa612af94102d…`** | `636251fc29a62e37…` | `bd0b7d35aca2ae5b…` |
| p5 | `53d4d7107d2cead5…` | **`8fd85e6f2dd9f00d…`** | `bd0b7d35aca2ae5b…` |

### 3.2 changed / unchanged 对照

```
p1 : changed=['row_panel']  unchanged=['persistent', 'half_panel']
p2 : changed=['persistent'] unchanged=['row_panel', 'half_panel']
p3b: changed=['half_panel'] unchanged=['row_panel', 'persistent']
p4 : changed=['row_panel']  unchanged=['persistent', 'half_panel']
p5 : changed=['persistent'] unchanged=['row_panel', 'half_panel']
```

### 3.3 各候选关键指标（chars/同步/flag/指令计数）

| arm.path | chars | sync_notify/wait | intra_notify/wait | intra_id_max | asc_lock | mmad | gm2l1 | l0c2ub | l0c2gm | ub2gm | simt/simd |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base.row_panel | 66431 | 35/35 | 0/8 | 20 | 0 | 7 | 8 | 4 | 3 | 7 | 9/661 |
| p1.row_panel | 66604 | 35/35 | 0/8 | 20 | 0 | 7 | 8 | 4 | 3 | 7 | 9/661 |
| base.persistent | 71268 | 59/59 | 0/16 | 22 | 0 | 7 | 8 | 4 | 3 | 7 | 9/661 |
| p2.persistent | 71031 | 59/59 | 0/16 | 22 | 0 | 7 | 8 | 4 | 3 | 7 | 9/661 |
| p5.persistent | 72360 | 63/63 | 0/16 | 22 | 0 | 7 | 8 | 4 | 3 | 7 | 9/661 |
| base.half_panel | 210640 | 82/82 | 0/28 | 30 | 54 | 16 | 22 | 10 | 6 | 19 | 27/1651 |
| p3b.half_panel | 202539 | 74/74 | 0/28 | 30 | 50 | 16 | 28 | 10 | 6 | 19 | 27/1651 |
| base.row_panel（p4 对照） | 66431 | 35/35 | 0/8 | 20 | 0 | 7 | 8 | 4 | 3 | 7 | 9/661 |
| p4.row_panel | 104925 | 51/51 | 0/14 | 17 | 8 | 10 | 14 | 6 | 4 | 11 | 15/991 |

- P5 的 compile-only 额外证据：`asc_copy_gm2l1_nd2nz` 目标地址含 `(w & 1) * 16384` 偏移（四组 L1 槽 = 256 KB ≤ 512 KB），`sync_notify/wait 59→63`（动态 event id `(w & 1)`）、`intra_arrive/wait 14/16` 与 max intra id 23 不变、`asc_lock 0`、静态 event id 最大 6→7，无跨核分配错误或 high-water warning。
- P3（静态展开版）编译失败记录：`InternalError: Check failed: cross_core_base >= 0 (-1 vs. 0) : Ascend AutoSchedule cannot allocate 1 contiguous cross-core flag slots without overlapping explicit cross-core flags or safely reusable auto-scheduled flags`（`profiles/codegen/probe3/report.json`）。

---

## 4. bench 协议参数与生产口径对齐

### 4.1 本次 bench 实际参数

| 项 | 值 |
|---|---|
| 工具/版本 | `bench.py`（从 perf14 复制，未改口径），venv-ascend950，CANN 9.2.1，TileLang ascend 0.1.15 |
| 轮数 | wl1=3 轮；wl23=3 轮；wl2 补测=7 轮；wl3 补测=5 轮 |
| arms | 每窗口 base + 候选（含同码对照臂） |
| 交错方式 | 每轮每个 workload 内 arm 顺序 `((r + wi) + i) % n_arms` 轮转；每臂每 workload 取轮中位；保留全部 samples 与 raw profile 目录 |
| 每次采集调用 | `calls=1`：子进程里 `torch.npu.set_device(0)` → 加载候选模块 → `torch.load(args.pt)` → 搬到 NPU → `torch.npu.synchronize()` → `fn(*args)` 一次 → `torch.npu.synchronize()` |
| 输入 | 每 capture 用 CPU `torch.Generator(seed=0)` 重新生成 `randn` 并转 dtype；每次采集新进程 |
| profiler 命令 | `msopprof --output=<dir> --launch-count=1 --warm-up=0 --aic-metrics=BasicInfo,PipeUtilization,ArithmeticUtilization,Memory,MemoryUB,MemoryL0,L2Cache,ResourceConflictRatio --kernel-name=main python run.py` |
| 指标读取 | `OpBasicInfo.csv` 的 `Task Duration(us)`（本次每 capture 均 1 行 `main_kernel`；74 行全部 Block Dim 正确：780m=16、2p7b/grouped=28） |
| 预热 | profiler 窗口内 `--warm-up=0`；窗口外 bench.py 先对每个 (arm, workload) 做模块加载 + 编译 + 一次真实 NPU launch + synchronize（pre-warm） |
| 频率/power | **无显式锁频**（bench、env.sh、生产 reporting 均无 `npu-smi set`/frequency lock 步骤）；全部 74 行 `OpBasicInfo.csv` 的 `Current Freq = Rated Freq = 1650` |
| 用卡前检查 | 每次窗口前 `npu-smi info` + `ps` 确认 NPU 0 无进程、无其他 msopprof/bench 并发 |

### 4.2 与生产报告口径的对照

| 项 | 本次 bench | 生产报告（`examples/TileOPs/reports/tileops/20261203_052906_725766_SSDChunkCouplingFwdOp/benchmark.json`） |
|---|---|---|
| profiler | `msopprof`，`Task Duration(us)`（kernel-only） | `prof_mode=msprof`，`op_name=main_kernel`，`t_op_us` 来自同一 `Task Duration(us)` |
| kernel 过滤 | `--kernel-name=main` | `kernel_name_requested=main`、`kernel_name_resolved=main` |
| 样本数 | 每次 capture 1 个 launch（`launch-count=1`），跨轮取中位 | `sample_count=1`（单次采集单样本） |
| `--warm-up` | 窗口内 0；窗口外 bench.py 做一次 pre-warm launch | 当前 `tileops/benchmark/msprof.py` 默认 `TILEOPS_MSPROF_LAUNCH_COUNT=10`、`TILEOPS_MSPROF_WARM_UP=5`；`reporting/runner.py` 未覆写这两个 env；历史报告 artifact 为 `sample_count=1` |
| 采集指标 | 全量：`BasicInfo,PipeUtilization,ArithmeticUtilization,Memory,MemoryUB,MemoryL0,L2Cache,ResourceConflictRatio`（兼做 pipe 诊断） | `benchmark_profiler_args` 传 `--aic-metrics=Roofline` |
| 统计 | 同窗口交错多臂、每臂 ≥3 轮、中位 + 配对方向 | 单次生产报告每 case 1 个 `t_op_us`；生产 3 次报告后再取中位（perf13 采纳口径） |
| 频率 | 未锁频；实测 1650/1650 | 未锁频；同一字段口径 |

**对齐结论**：核心判据字段一致（同 `msopprof` kernel-only `Task Duration(us)`、同 `--kernel-name=main`、同单调用窗口）；历史生产报告 artifact 的 `sample_count=1` 与本轮每次 capture 的单 launch 一致；差异在指标集（本轮多带 PipeUtilization/Memory 等诊断项，生产仅 Roofline）以及若今天重跑 `tileops.reporting.cli` 会走 `msprof.py` 当前的默认 `launch-count=10 / warm-up=5`（`runner.py` 未覆写）——若后续正式验收需要严格复现生产新口径，应在生产报告侧统一这两项或显式设置 `TILEOPS_MSPROF_LAUNCH_COUNT/WARM_UP`。本轮所有结论均基于同窗口交错 3/5/7 轮中位与配对方向，不依赖单次采样。
