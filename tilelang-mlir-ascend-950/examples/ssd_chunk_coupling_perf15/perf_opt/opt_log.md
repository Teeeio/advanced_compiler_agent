# SSDChunkCouplingFwdOp — perf15：用户指定顺序的 5 个探针

- 任务目录：`examples/ssd_chunk_coupling_perf15/perf_opt/`
- 冻结基线：`deployed_baseline.py` = 部署生效件副本，sha256 `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e`（未改部署件）
- 平台/口径：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡 28 Cube / 56 Vector；
  `msopprof --launch-count=1 --warm-up=0 --kernel-name=main`，`OpBasicInfo*.csv` 的 `Task Duration(us)`；
  同窗口交错多臂，每臂每 workload ≥3 轮取中位，原始样本保留在 `profiles/*.json` 与 `logs/`。
- 裁决规则：同窗口中位改善 ≥3% 且配对同向才采纳；1%–3% 记录为可组合候选；生成码未变的路径不重复测量。
- 并行说明：同一台机上另一个任务（`examples/ssd_chunk_coupling_perf14`）在运行自己的测量进程；本目录测量前都会确认 NPU 空闲，未与对方测量重叠。

## 0. 探针目录与生成码核对

`codegen_check.py` 对三个 tune 几何分别调用 path-specific 工厂并取 `get_kernel_source()` sha256
（`profiles/codegen/all/report.json`）：

| 探针 | 文件 | 改动（AST 仅目标函数变） | 目标路径生成码 sha（base → cand） | 另外两条路径 |
|---|---|---|---|---|
| P1 | `probe1_row_zh16.py` | row-panel 局部 `zh = TUNED_ZERO_SLICE` → `zh = 16`（全局 `TUNED_ZERO_SLICE` 不改） | row_panel `53d4d710…` → `7b947c06…` | persistent/persistent `636251fc…`、half_panel `bd0b7d35…` 逐字节不变 |
| P2 | `probe2_persist_zh32.py` | persistent 局部 `zh = 16` → `zh = 32` | persistent `636251fc…` → `138e8018…` | row_panel `53d4d710…`、half_panel `bd0b7d35…` 不变 |
| P3（失败） | `probe3_half_lightstage.py` | half_panel 轻块静态展开（lightA/lightB 分支） | 编译失败 | — |
| P3b（替代） | `probe3b_half_lightslots.py` | half_panel 轻块扁平双槽 L1（`lcl/lb0/lb1`，2×BL 行）+ 循环前 hoist 两任务载入（保持单一 band0/band1 静态体） | half_panel `bd0b7d35…` → `f1843836…` | row_panel/persistent 不变 |
| P4 | `probe4_row28_halfband.py` | 780m（panels==16）路由到新 `row_halfband` 工厂：28 块 × 32 半带任务（4 块 2×band0 + 24 块 1 任务），band body 保留基线 `cvh0/coh0+cvh1/coh1`、`x1/y1+x1b/y1b` 组合双缓冲、`zh=8` | row_panel `53d4d710…` → `744fa612…` | persistent `636251fc…`、half_panel `bd0b7d35…` 不变 |
| P5 | `probe5_persistent_prefetch.py` | persistent L1 四缓冲 `cl1a/cl1b/bl1a/bl1b` 各 2 版本 + `T.Pipelined(nlocal, num_stages=2)`（compile-only 先查） | persistent `636251fc…` → `8fd85e6f…` | row_panel/half_panel 不变 |

补充：P3 静态展开编译错误为
`InternalError: Check failed: cross_core_base >= 0 (-1 vs. 0) : Ascend AutoSchedule cannot allocate 1 contiguous cross-core flag slots without overlapping explicit cross-core flags or safely reusable auto-scheduled flags`
（与 perf14 round2_C 同一错误）；故改用不增加静态跨核同步点的 P3b。

P3b 生成码计数（`profiles/codegen/probe3b/`）：`intra_wait 28` 不变、`intra_id_max 30` 不变，
`sync_notify/wait 82→74`、`asc_lock 54→50`、`gm2l1 22→28`（hoist 双槽载入）。

**零写回循环 trip 证据（生成码 grep，`profiles/codegen/all/*.cce`）**

| 路径 | 基线 | 候选 |
|---|---|---|
| row_panel（780m） | `z<4`, `z<4`, `z<8` | P1 `zh=16`：`z<2`, `z<2`, `z<4`（trip 减半，符合预期） |
| persistent（grouped） | `z<2`, `z<2`, `z<4` | P2 `zh=32`：只剩 `z<2`（两个 `zc` 循环 trip=1 被展开消除，`zq` 4→2） |
| half_panel（2p7b） | 9 个零循环（2/4 ×4 + 2） | P2/P3b 与 base 相同（未动 `zh`） |

**P3b 生成码观察**：`asc_copy_gm2l1` 静态点数 11→14（hoist 的 light 分支多出 3 个带 `if` 守卫的载入点），light 循环每次迭代仍重算 `condval` 分支（`w==0 && block_idx<16`），与 `aiv_scalar 1.086→1.183` 的上升一致，是 P3b 在 2p7b 上变慢的候选机制之一。

P5 compile-only 生成码证据（`profiles/codegen/probe5/`）：
- L1 双槽偏移生效：`asc_copy_gm2l1_nd2nz` 目标地址含 `(w & 1) * 16384` 偏移，四组 L1 槽 = 256 KB（≤512 KB）。
- 同步计数：`sync_notify/wait 59→63`（+4，动态 event id `(w & 1)`）；`intra_arrive 14→14`、`intra_wait 16→16` 不变；最大 intra flag id 23 不变；`asc_lock 0→0`；无跨核分配错误、无 high-water warning；静态 event id 最大 6→7。

## 1. 精度门（`--level all`，当前完成）

| 探针 | 结果 | 日志 |
|---|---|---|
| P1 | L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`[PRECISION_PASS] max_diff=0.125`，rc=0（215.6 s） | `logs/probe1_level_all.log` |
| P2 | L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`[PRECISION_PASS] max_diff=0.125`，rc=0（117.6 s） | `logs/probe2_level_all.log` |
| P3b | L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`[PRECISION_PASS] max_diff=0.125`，rc=0（71.9 s） | `logs/probe3b_level_all.log` |
| P4 | L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`[PRECISION_PASS] max_diff=0.125`，rc=0（20.5 s） | `logs/probe4_level_all.log` |
| P5 | 先 compile-only 同步/flag 水位检查通过（见 §0），随后 `--level all` L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`[PRECISION_PASS] max_diff=0.125`，rc=0（129.3 s） | `logs/probe5_level_all.log` |

## 2. 同窗口测量

### 2.1 窗口 wl1_probes14（workload `mamba2-780m-float16`，3 轮，arms base/p1/p4）

原始样本与 raw profile 目录见 `profiles/wl1_probes14.json`，stdout 见 `logs/wl1_probes14.stdout`。

| arm | 候选 | 原始 samples (µs) | 中位 (µs) | 相对 base | 配对同向（改善方向） | 结论 |
|---|---|---|---:|---:|---:|---|
| base | `deployed_baseline.py`（sha `256677b3…`） | 5.099 / 5.261 / 5.329 | 5.261 | — | — | — |
| p1 | `probe1_row_zh16.py`（row-panel 局部 zh=16） | 5.194 / 5.197 / 5.212 | 5.197 | **−1.22%** | 2/3 | 未过 ≥3% 门；落在 1%–3%，**记录为可组合候选**（与 zh=16 单独无收益、组合才有效的先例一致），不采纳 |
| p4 | `probe4_row28_halfband.py`（780m 28 块半带装箱） | 4.796 / 5.479 / 5.437 | 5.437 | **+3.35%**（变慢） | 1/3 | 不采纳；方向与 perf8 P2 的 +2.62% 一致，说明 perf10 组合双缓冲没有反转该装箱结论 |

备注：p4 文件 sha `e691763f…`、生成码 sha `744fa612…`（重写为保留基线 row-panel 组合双缓冲后的版本），block_dim=28 确认新路径生效。

**Pipe 分解（同窗口 `PipeUtilization.csv` 中位，单位 µs，CPU 离线解析）**

| 指标 | base | p1 | p4 |
|---|---:|---:|---:|
| aic mean / max | 3.563 / 3.990 | 3.499 / 3.959 | 3.054 / **4.530** |
| aic_mte2 | 2.212 | 2.169 | 1.438 |
| aic_fixpipe | 0.916 | 0.897 | 0.573 |
| aic_mte1 | 0.827 | 0.825 | 0.475 |
| aic_cube | 0.776 | 0.776 | 0.443 |
| aiv mean / max | 3.982 / 4.484 | 3.925 / 4.450 | 3.450 / **4.715** |
| aiv_vec | 0.487 | 0.528 | 0.278 |
| aiv_scalar | 0.633 | 0.679 | 0.850 |
| aiv_mte3 | 1.154 | 1.148 | 0.739 |

判读：
- P1：`aiv_scalar` 0.633→0.679（局部 `zh=16` 多了一段零填充 SIMT 摊到静态体里，但零写回循环 trip 减半），`aiv_vec` 0.487→0.528（零填充 SIMT 字节 2×），`aic_mte2` 略降（窗口噪声量级）；中位 −1.22%、配对 2/3，符合"小改动被噪声带覆盖"的预期，记为可组合候选。
- P4：均值显著下降（aic 3.563→3.054、aiv 3.982→3.450，block 数 28 vs 16 摊薄了每块平均），但 **max 明显上升**（aic max 3.990→4.530、aiv max 4.484→4.715）：4 个重块各跑 2×band0（256 KB，串行两段），成为新的尾块瓶颈；与 perf8 P2 "+2.62%" 同机制。总时延中位 5.437（+3.35%），配对仅 1/3 更快 → 不采纳。

### 2.2 窗口 wl23_probes235（workload `mamba2-grouped-prefill-float16` 与 `mamba2-2p7b-bfloat16`，3 轮，arms base/p2/p5/p3b）

原始样本与 raw profile 目录见 `profiles/wl23_probes235.json`，stdout 见 `logs/wl23_probes235.stdout`。

**grouped-prefill（30+ µs；P3b 在本 workload 上与 base 生成码相同，是天然噪声对照）**

| arm | 候选 | 原始 samples (µs) | 中位 (µs) | 相对 base | 配对同向 | 结论 |
|---|---|---|---:|---:|---:|---|
| base | `deployed_baseline.py` | 35.162 / 34.516 / 39.826 | 35.162 | — | — | — |
| p2 | persistent 局部 zh=32 | 36.266 / 34.571 / 35.621 | 35.621 | **+1.31%**（变慢） | 2/3 | 未过门，不采纳；与噪声对照同量级 |
| p5 | persistent L1 双槽 + Pipelined | 35.412 / 36.164 / 35.358 | 35.412 | **+0.71%**（变慢） | 2/3 | 未过门，不采纳 |
| p3b | half-panel 改动（grouped 生成码同 base） | 35.810 / 34.713 / 38.277 | 35.810 | **+1.84%** | 2/3 | 噪声对照：grouped 窗口约 ±2% |

**2p7b（6–8 µs，双峰噪声明显；P2/P5 在本 workload 上与 base 生成码相同）**

| arm | 候选 | 原始 samples (µs) | 中位 (µs) | 相对 base | 配对同向 | 结论 |
|---|---|---|---:|---:|---:|---|
| base | `deployed_baseline.py` | 6.680 / 6.606 / 7.382 | 6.680 | — | — | — |
| p2 | persistent zh=32（half_panel 生成码同 base） | 7.707 / 7.298 / 7.058 | 7.298 | +9.25% | 2/3 | 同码对照出现 9% 漂移 → 3 轮窗口噪声过大，需补测 |
| p5 | persistent 预取（half_panel 生成码同 base） | 7.302 / 6.902 / 7.040 | 7.040 | +5.39% | 2/3 | 同码对照 5% 漂移 → 噪声 |
| p3b | half_panel 轻块双槽 L1 | 7.945 / 7.752 / 7.782 | 7.782 | **+16.50%**（变慢） | 3/3 | 相对同码对照也慢 6.6%–10.6%，倾向真实回退；待 7 轮补测确认 |

Pipe 中位（同窗口 `PipeUtilization.csv`，µs）：

| workload | arm | aic mean/max | aic_mte2 | aic_fix | aic_mte1 | aiv mean/max | aiv_vec | aiv_scalar | aiv_mte3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grouped | base | 32.484 / 34.201 | 28.561 | 27.736 | 8.252 | 32.862 / 34.473 | 5.428 | 2.703 | 28.265 |
| grouped | p2 | 32.656 / 34.565 | 29.595 | 27.775 | 8.262 | 33.106 / 34.899 | 6.248 | 2.218 | 28.759 |
| grouped | p5 | 33.206 / 34.473 | 29.894 | 28.713 | 8.280 | 33.548 / 34.747 | 5.428 | 2.670 | 29.248 |
| grouped | p3b（同码对照） | 33.696 / 34.836 | 30.477 | 29.054 | 8.349 | 34.103 / 35.106 | 5.428 | 2.582 | 29.325 |
| 2p7b | base | 5.010 / 5.710 | 2.634 | 1.302 | 1.018 | 5.315 / 5.946 | 0.601 | 1.086 | 1.519 |
| 2p7b | p2（同码对照） | 5.471 / 6.304 | 3.050 | 1.396 | 1.012 | 5.738 / 6.525 | 0.601 | 1.081 | 1.609 |
| 2p7b | p5（同码对照） | 5.064 / 6.093 | 2.576 | 1.408 | 1.015 | 5.423 / 6.303 | 0.601 | 1.080 | 1.535 |
| 2p7b | p3b | 5.759 / 6.794 | 2.820 | 1.198 | 0.852 | 6.045 / 7.050 | 0.601 | 1.183 | 1.407 |

判读：
- grouped：p2/p5 与同码对照 p3b 的偏差都在 ±2% 内（中位 +1.3% / +0.7% / +1.8%），无任何方向性收益；P2（zh=32）与 P5（L1 双槽 Pipelined）都不采纳。p2 的 `aiv_vec 5.428→6.248`（零填充 SIMT 字节 2×）与 p5 的 `mte2 28.561→29.894`（双槽未见改善）也支持无收益。
- 2p7b：P3b 的 `aiv_scalar 1.086→1.183`、`aic_mte2 2.634→2.820` 且最大块 aiv 6.045→6.84（max 7.050）升高，说明双槽 hoist 后反而损失了 light 块任务间流水；但 base/p2/p5 同码三臂中位相差 5%–9%，3 轮窗口分辩力不足，补测 7 轮后裁决。

### 2.3 补测窗口 wl2_probes3b_r7（workload `mamba2-2p7b-bfloat16`，7 轮，arms base/p3b/p2 对照）

原始样本见 `profiles/wl2_probes3b_r7.json`，stdout 见 `logs/wl2_probes3b_r7.stdout`。

| arm | 候选 | 原始 samples (µs) | 中位 (µs) | 相对 base | 配对更快 | 结论 |
|---|---|---|---:|---:|---:|---|
| base | `deployed_baseline.py` | 7.105 / 7.502 / 6.896 / 6.709 / 6.699 / 7.226 / 7.103 | 7.103 | — | — | — |
| p3b | half_panel 轻块双槽 L1 | 7.499 / 7.877 / 7.660 / 7.678 / 7.192 / 7.325 / 7.994 | 7.660 | **+7.84%**（变慢） | 0/7 | **回退，不采纳**（7/7 配对均慢，非噪声） |
| p2 | persistent zh=32（half_panel 同 base 生成码） | 6.729 / 6.839 / 6.904 / 7.077 / 6.824 / 6.921 / 6.911 | 6.904 | −2.80% | 4/7 | 同码对照：7 轮下仍存 ±2.8% 臂间噪声，但 P3b 的 +7.8% 明显超出该噪声带 |

Pipe 中位（7 轮 `PipeUtilization.csv`）：

| arm | aic mean/max | aic_mte2 | aic_fix | aic_mte1 | aiv mean/max | aiv_vec | aiv_scalar | aiv_mte3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 5.115 / 6.128 | 2.611 | 1.371 | 1.018 | 5.435 / 6.375 | 0.601 | 1.094 | 1.592 |
| p2（同码对照） | 5.107 / 5.815 | 2.685 | 1.364 | 1.026 | 5.467 / 6.063 | 0.601 | 1.098 | 1.589 |
| p3b | 5.664 / 6.672 | 2.726 | 1.200 | 0.853 | 5.963 / 6.929 | 0.601 | 1.074 | 1.405 |

判读：P3b 的 `fix`、`mte1`、`mte3` 单项都更低，但 aic/aiv mean 与 max 均上升（aiv max 6.375→6.929）；生成码里两任务的 5–6 条 `asc_copy_gm2l1` 被全部 hoist 到 light 循环前，并插入一条 `asc_sync_notify/wait(PIPE_MTE2, PIPE_MTE1, 0)`，等价于把两个任务的载入全部串行到计算之前，丢失了基线的"任务1 载入与任务0 计算重叠"机会；`asc_copy_gm2l1` 调用点 11→14（`codegen_check.py` 的 `gm2l1` 计数含 `nd2nz`，22→28）、light 循环反复重算 `condval` 分支也贡献标量开销。该方向（扁平双槽 + 全 hoist）在此工具链/结构下回退，不采纳；若重启方向应改为"任务1 载入在任务0 计算中途插入"的异步流水，而不是全部前置。

### 2.4 补测窗口 wl3_probes25_r5（workload `mamba2-grouped-prefill-float16`，5 轮，arms base/p2/p5/p3b 对照）

原始样本见 `profiles/wl3_probes25_r5.json`，stdout 见 `logs/wl3_probes25_r5.stdout`。

| arm | 候选 | 原始 samples (µs) | 中位 (µs) | 相对 base | 配对更快 | 结论 |
|---|---|---|---:|---:|---:|---|
| base | `deployed_baseline.py` | 35.184 / 34.453 / 34.517 / 34.031 / 35.067 | 34.517 | — | — | — |
| p2 | persistent 局部 zh=32 | 35.065 / 34.622 / 35.678 / 35.699 / 34.471 | 35.065 | **+1.59%**（变慢） | 2/5 | 未过门，不采纳 |
| p5 | persistent L1 双槽 + Pipelined | 34.705 / 34.912 / 35.174 / 35.272 / 36.338 | 35.174 | **+1.90%**（变慢） | 1/5 | 未过门，不采纳 |
| p3b（同码对照） | half-panel 改动（grouped 生成码同 base） | 35.968 / 35.094 / 34.236 / 35.003 / 35.279 | 35.094 | +1.67% | 1/5 | 对照噪声：grouped 窗口约 ±2% |

Pipe 中位（5 轮）：

| arm | aic mean/max | aic_mte2 | aic_fix | aic_mte1 | aiv mean/max | aiv_vec | aiv_scalar | aiv_mte3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 32.342 / 34.135 | 28.900 | 27.093 | 8.308 | 32.473 / 33.781 | 5.428 | 2.695 | 27.641 |
| p2 | 32.661 / 34.024 | 29.583 | 27.070 | 8.347 | 32.824 / 34.357 | 6.249 | 2.223 | 28.248 |
| p5 | 33.104 / 34.319 | 29.798 | 28.044 | 8.300 | 33.343 / 34.481 | 5.428 | 2.700 | 28.441 |
| p3b（对照） | 32.347 / 34.109 | 29.298 | 27.746 | 8.342 | 32.719 / 34.382 | 5.428 | 2.554 | 27.958 |

判读：5 轮补测与 3 轮窗口结论一致（p2 +1.3%/+1.6%、p5 +0.7%/+1.9%），三臂相对同码对照都在 ±2% 带宽内，无任何 ≥3% 改善。P2 的 `aiv_vec 5.428→6.249`（`zh=32` 使零填充 SIMT 字节再翻倍）确认代价；P5 的 `aic_mte2 28.900→29.798` 确认双槽 Pipelined 没有转化为载入收益。**P2、P5 均不采纳。**

## 3. 最终裁决（全部探针）

| 探针 | 路径 | 关键数字 | 裁决 |
|---|---|---|---|
| P1 row-panel 局部 zh=16 | 780m | 5.261→5.197（**−1.22%**，配对 2/3） | 未过 ≥3% 门；落在 1%–3%，**记录为可组合候选**，不采纳 |
| P2 persistent 局部 zh=32 | grouped | 3 轮 +1.31% / 5 轮 +1.59%（变慢） | **不采纳**（无收益且略慢，aiv_vec +15%） |
| P3 静态展开 light（+P3b 替代） | 2p7b | P3 编译失败（跨核 flag 槽）；P3b 7 轮 **+7.84%**（0/7 更快） | **不采纳**（P3 blocked；P3b 明确回退） |
| P4 780m 28 块半带装箱 | 780m | 5.261→5.437（**+3.35%** 变慢） | **不采纳**（重块尾波 max 上升，与 perf8 +2.62% 同向） |
| P5 persistent L1 双槽 Pipelined | grouped | compile-only：sync 59→63、intra 14/16 与 max id 23 不变、`asc_lock 0`、L1 `(w&1)*16384` 双槽；实测 3 轮 +0.71% / 5 轮 +1.90% | **不采纳**（compile 安全但无性能收益） |

其余结论：
- **部署件未改**：`.../ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` sha256 仍为 `256677b3…`；所有候选均在冻结副本 `deployed_baseline.py` 上派生。
- **精度门**：P1/P2/P3b/P4/P5 全部 `--level all` 通过（L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`）；P3 编译失败。
- **生成码同一性**：每个候选只改目标路径（生成码 sha 表见 §0），其余两条路径逐字节不变。
- **结构化记录**：`perf_records.jsonl`（18 行）由 `make_records.py` 从 4 个窗口 JSON 生成；原始样本/raw profile 保存在 `profiles/` 与 `logs/`。
