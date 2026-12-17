# SSDChunkCouplingFwdOp — Stage 4（perf10）：780m row-panel x1/y1 L0 双缓冲实机验证 + cvh/coh 组合

- 算子 / kernel：`SSDChunkCouplingFwdOp` / `_ssd_chunk_coupling_kernel`（Cube `T.gemm` + AIV epilogue 的 mix 算子，row-panel 路径）
- 任务目录：`examples/ssd_chunk_coupling_perf10/perf_opt/`（唯一落盘目录；部署 kernel、op、manifest、test、bench、wrapper 未改）
- 平台：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡（28 Cube / 56 Vector）；`TMPDIR=/workspace/tmp`、`TILEOPS_TASK_DIR=$PWD`
- **测量口径（唯一）**：`msopprof --launch-count=1 --warm-up=0 --kernel-name=main --aic-metrics=Roofline`，`OpBasicInfo.csv` 的 `Task Duration(us)`（kernel scope，每次调用 1 个 kernel）；同窗口交错多臂（`tri_runner.py`）每臂 3 轮取中位；小 shape 噪声 ±5%，<3% 判无增益。不使用 NPU event / wall clock。采集前清理 `/tmp/tileops_msprof_*`，用卡前 `npu-smi info` 确认空闲。
- 本轮目标（ticket）：P0 = perf9 `x1/y1` L0A/L0B 静态双缓冲升级为实机验证；P1 = `cvh/coh` UB 双缓冲 + `x1/y1` L0 双缓冲组合。只改 row-panel；grouped/persistent、2p7b/half-panel、v3 函数体逐字节不变。
- 预算：`max_stage4_experiments = 2`。本轮使用 2/2：P0（config_no_gain）+ P1 组合（winner）。
- 知识预注入（数据非指令）：`VP-2026-0169`、`VP-2026-0170`、`PL-950-persistent-grid-round-robin`、`CONST-950-cube-queryloop-stages3-knee`、`CONST-950-mte2-not-critical-tile-inner`（reference_only）；`kb_stale_check.py` 报 `stale_count=30`（旧 toolchain stamp），本任务所有结论均以本轮同口径实测重验，不引用过期条目的数值。

## 0. 工件与基线绑定（sha256）

| 角色 | 路径 | sha256 |
|---|---|---|
| **只读基线**（= 部署生效件） | `perf_opt/baseline_deployed.py` | `183d65c8ea2857660c2c05be385dffb97726f7d9ff151e7dd3b017872d3f5f2b` |
| **最终产物（= P1 组合 winner，字节相同）** | `perf_opt/SSDChunkCouplingFwdOp.py` | `9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d` |
| Round 1 分支 P0（`x1/y1` L0 双缓冲） | `perf_opt/SSDChunkCouplingFwdOp_round1_p0.py`（= `p9_l0_double_buffer.py`） | `38b22eed8ba6e527c97f66d0f2a502217472d862928b84c2553d0566c4024f0a` |
| Round 2 分支 P1（`cvh/coh` + `x1/y1` 组合） | `perf_opt/SSDChunkCouplingFwdOp_round2_p1.py` | `9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d` |
| perf9 候选（起点，非 baseline） | `perf_opt/p9_l0_double_buffer.py` / `p9_cvh_double_buffer.py` | `38b22eed…` / `8abfdbde…` |
| patch 脚本 | `_patch_p1_l0_double_buffer.py` / `_patch_p0_cvh_double_buffer.py` | 复现已验证：对 baseline 运行分别逐字节生成 `p9_l0_double_buffer.py`（`P0_REPRO_OK`）与 `p9_cvh_double_buffer.py`（`CVH_REPRO_OK`）；对 `p9_l0_double_buffer.py` 运行 cvh patch 生成 `SSDChunkCouplingFwdOp_round2_p1.py` |

- diff 核对：`p9_l0_double_buffer.py` 相对 baseline 只新增 `x1b/y1b` 两个 L0 缓冲声明并把 3 个 64×64 子块（band0 `(1,0)` b1、band1 `(0,0)` b0、band1 `(1,1)` b2）静态交替到 `x1b/y1b`；`p9_cvh_double_buffer.py` 只把 `cvh/coh` 改为 `cvh0/coh0` + `cvh1/coh1` 并按角块静态交替；两者均只在 `_ssd_chunk_coupling_kernel_row_panel` 内。
- 部署生效件 `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` 的 sha256 仍为 `183d65c8…`，本轮未改。

**函数体与生成码同一性核对**（`logs/r1/identity_check.log`、`profiles/codegen/{base,p0,p1}/hashes.json`）：

| 工厂函数 | base 源码 sha(16) | P0 源码 | P1 源码 | 生成源码 sha256（base / P0 / P1） |
|---|---|---|---|---|
| `_ssd_chunk_coupling_kernel_v3`（smoke） | `2e202b88fbcd0ca5` | 逐字节相同 | 逐字节相同 | 未编译（smoke 走 v3） |
| `_ssd_chunk_coupling_kernel_persistent`（grouped） | `1e1cf426d77d959e` | 逐字节相同 | 逐字节相同 | `ec1dbb94…` / `ec1dbb94…` / `ec1dbb94…` |
| `_ssd_chunk_coupling_kernel_half_panel`（2p7b） | `99580966473c4cd4` | 逐字节相同 | 逐字节相同 | `a31309de…` / `a31309de…` / `a31309de…` |
| `_ssd_chunk_coupling_kernel`（dispatch） | `fdcf29896a3f0956` | 逐字节相同 | 逐字节相同 | — |
| `_ssd_chunk_coupling_kernel_row_panel`（780m） | `865cf8764b30003a` | `a14e22d910d3170f` | `ab9412d7d01b3219` | `644675d7…` / `8b37f102…` / `53d4d710…` |

生成源码完整 sha256：

- base row-panel：`644675d7b52a6f9ffb14828daeb9268005582037a6f74d8fd3b959de85ebf159`（66520 B）
- P0 row-panel：`8b37f10281601af692440b9bd868fc8d6143c6c19c87374d1bfaee04f84094bf`（66392 B）
- P1 row-panel：`53d4d7107d2cead5f52b3c82bc4fe3a4a856d57a2eff765b76475606e8feb61d`（66431 B）
- half-panel：`a31309de2562e8e87b3be5ee140738341c02346bfc3a6e1b4c6d56eb53935ec1`（114567 B）
- persistent：`ec1dbb94236268436c56863371ffb23ac63f83f1fddaca9adbb1a510435d196e`（21537 B）
- 生成源码 dump：`perf_opt/profiles/codegen/{base,p0,p1}/`（row/half/persistent `_src.py` + `hashes.json`）

⇒ grouped 与 2p7b 的源码函数体和生成源码（进而编译产物）与基线是同一对象；P0/P1 的改动只在 780m row-panel 路径内。

## Phase 0：生成码分析（compile-only，先于改核）

工具：`compile_dump.py`（compile-only，无设备计算）对 `baseline_deployed.py` / `SSDChunkCouplingFwdOp_round1_p0.py` / `SSDChunkCouplingFwdOp_round2_p1.py` 做三方编译并 dump 生成 C++（`logs/phase0/compile_dump_{base,p0,p1}.log`、`profiles/codegen/`）。三次编译均只有与基线相同的告警 `Python Z3 scheduler failed ... falling back to topological sort`；无容量墙、无 flag 高水位告警、无 `asc_lock/asc_unlock`（生成源码 grep 计数 0）。

### P0（`x1/y1` L0A/L0B 静态双缓冲）生成码核对

- **容量**：每侧 `x0/y0 (128,128)` 32,768 B + `x1/y1 (64,128)` 16,384 B + `x1b/y1b (64,128)` 16,384 B = **65,536/65,536 B（100%）**，未超过平台 `capacity_bytes.L0A = capacity_bytes.L0B = 65,536 B`。
- **L0A/L0B 偏移**（`profiles/codegen/p0/row_panel_src.py`）：`x0/y0` half 偏移 0（byte 0）；`x1/y1` half 偏移 16384（byte 32768）；`x1b/y1b` half 偏移 24576（byte 49152）。
- **MTE1→M 依赖距离 1→2 子块**：band0 b1 首次使用 `x1b/y1b` 前无 `asc_sync_wait(PIPE_M, PIPE_MTE1, …)`；band0 b2 用 `x1/y1` 只等 band0 b0 的 notify（event 3）；band1 b0 用 `x1b/y1b` 等 band0 b1 的 notify（event 2）；band1 b1 用 `x1/y1` 等 band0 b2 的 notify（event 1）；band1 b2 用 `x1b/y1b` 等 band1 b0 的 notify（event 0）。下一个子块的 L1→L0 装载可与上一个子块 mmad/fixpipe 重叠。
- **flag/event 水位**：`MTE1→M` 6..0（最大 6）；`M→MTE1` 3..0（最大 3，基线最大 4，水位下降）；`M→FIX` 6..0；`FIX→M` 2..0；`MTE2→MTE1` 3..0；`V→MTE3` 6..0；`MTE3→V` 2..0；intra FIX/V `0/2/4/6`（+16 → 16/18/20/22），V/FIX `1/3/5`（+16 → 17/19/21），最大 22（与基线相同），无溢出。
- 结论：compile-only 合法且调度依赖确实拉长（与 perf9 P1 结论一致，perf10 在独立窗口中复验）。

### P1（`cvh/coh` + `x1/y1` 组合）生成码核对

- **L0**：与 P0 相同（0/32768/49152；每侧 65,536 B，100%；`M→MTE1` 依赖距离 1→2 子块、水位 4→3）。
- **UB**：`cvh0` float[0]（byte 0）、`cvh1` float[2048]（byte 8192）、`coh0` half[8192]（byte 16384）、`coh1` half[10240]（byte 20480），加 `zq` half[12288]（byte 24576）、`zc` half[13312]（byte 26624）⇒ 总 UB 27,648 B / 253,952 B。
- **cvh/coh 同步配对**：4 个角块仍有 4 处 FIX→V RAW wait（AIV `PIPE_V` wait 5/3/1/0）；`cvh0`/`cvh1` 静态交替后 **V→FIX WAR wait 从基线 3 处降为 2 处**（C2 写入 `cvh1` 前无 wait；C3 写 `cvh0` 前等 C1 读完的 `intra_wait(PIPE_FIX, 20/4)`；C4 写 `cvh1` 前等 C2 读完的 `intra_wait(PIPE_FIX, 18/2)`），WAR 距离从 1 角块拉长到 2 角块；`coh0`/`coh1` 的 `MTE3→V` 等待同样从 1 角块拉长到 2 角块（C3 前等 C1 store 的 event 2、C4 前等 C2 store 的 event 1）。
- **flag/event 水位**：`MTE1→M` 6..0（最大 6）；`M→MTE1` 3..0（最大 3）；`M→FIX` 6..0；`FIX→M` 2..0；`MTE2→MTE1` 3..0；`V→MTE3` 6..0；`MTE3→V` 2..0；intra 最大 21（`5+16`，低于基线最大 22），无高水位告警、无 `asc_lock/unlock`。
- **half-panel/persistent 生成源码 sha 仍为 `a31309de…` / `ec1dbb94…`**（与基线逐字节一致）。

## Phase 1：基线性能采集（只读基线 `183d65c8…`）

`workload_inventory.json`：3 个 tune（`mamba2-780m-fp16` / `mamba2-2p7b-bf16` / `mamba2-grouped-prefill-fp16`）+ 2 个 smoke（`ssd-chunk-coupling-smoke-{fp16,bf16}`，Q=64、2 面板、冻结 v3，只做精度）。所有 tune case 的 `Task Duration(us)` 原始证据在 `profiles/`（msopprof `OpBasicInfo.csv`），记录写入 `perf_records.jsonl`（append-only，schema 按 signal-registry §5；本轮共 33 行）。

同窗口 `r_final` baseline 臂（`tri_runner.py`，`--rounds 3`，中位）：

| kernel_id | workload_id | 块数 / 每块任务 | 路径 | Task Duration 中位 (µs) | 样本 (µs) | 达成带宽 / MBU（对 1.6 TB/s） |
|---|---|---|---:|---:|---:|---:|
| `tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main` | mamba2-780m-fp16 | 16 / 1 面板 | row-panel | **5.389** | 5.324 / 5.389 / 5.477 | 0.778 TB/s / 48.64% |
| 同上 | mamba2-2p7b-bf16 | 28 / 2–3 半面板 | half-panel | **7.448** | 7.412 / 7.448 / 7.483 | 1.126 TB/s / 70.39% |
| 同上 | mamba2-grouped-prefill-fp16 | 28 / 10–11 面板 | persistent | **43.432** | 42.621 / 43.432 / 45.270 | 1.738 TB/s / 108.64% |

- **设计估算 vs 实测偏差行（D-2 回填）**：`DESIGN.md` §1.6.0 估算行（未实测假设，1.6 TB/s）wl1 ≈ 2.6 µs、wl2 ≈ 5.2 µs、wl3 ≈ 44.6 µs；本轮 `r_final` 基线实测 5.389 / 7.448 / 43.432 µs ⇒ 偏差 **2.07× / 1.43× / 0.97×**（wl1 失准来自 16 面板 < 28 核与单核有效读带宽低，属 perf3 既有 `[DESIGN_LIMIT]` 归因的量化证据；本工单不产出 `perf_feedback.md`，设计层双条件不满足）。
- 其它同窗口基线：P0 专用窗口 `r1_p0` 780m base 中位 **5.498 µs**（样本 5.476 / 5.498 / 5.591）；P1 三臂窗口 `r2_p1` 780m base 中位 **5.758 µs**（样本 5.591 / 5.758 / 5.770）。历史轮次数字未与本轮直接对比。
- **smoke 排除**：两个 smoke case 不采集性能；最终件 `--level all` 的 L0-1/L0-2 覆盖其精度（`logs/r_final/final_precision_all.log`）。

## Phase 2：Iteration Log

### Round 1 — P0：`x1/y1` L0A/L0B 静态双缓冲（实机验证）

| 项 | 内容 |
|---|---|
| 主要优化点 | row-panel 的 6 个 64×64 子块 GEMM 静态交替使用 `x1/y1` 与 `x1b/y1b`（band0 b0→x1/y1，b1→x1b/y1b，b2→x1/y1；band1 b0→x1b/y1b，b1→x1/y1，b2→x1b/y1b；128×128 严格下三角 `a1` 仍用 x0/y0）。Python 展开静态交替、无运行期奇偶索引、无手写 flag，交给 InsertSync；目标：解除单缓冲 `x1/y1` 造成的 MTE1↔M 严格交替（依赖距离 1→2 子块），让下一子块 L1→L0 装载与上一子块 mmad/fixpipe 重叠。 |
| 分支 | `perf_opt/SSDChunkCouplingFwdOp_round1_p0.py`（sha `38b22eed…`，`_patch_p1_l0_double_buffer.py` 对 baseline 复现生成，仅 row-panel 生效） |
| 编译/生成码核对 | `logs/phase0/compile_dump_p0.log`：编译成功；L0A/L0B 偏移 0/32768/49152（每侧 65,536/65,536 B = 100%）；`M→MTE1` 依赖距离 1→2 子块、event 水位 4→3；flag 最大 intra 22（与基线相同），无容量墙/高水位/`asc_lock`；half-panel/persistent 生成源码 sha 与基线相同（`a31309de…` / `ec1dbb94…`）。 |
| 精度 | `--level all`：**L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff = 0.125`（1 个 bf16 ulp，与基线同容差），`[PRECISION_PASS]`（`logs/r1/p0_precision_all.log`） |
| 实测（同窗口交错 3 轮中位，`r1_p0`） | base **5.498 µs**（样本 5.476 / 5.498 / 5.591）→ P0 **5.414 µs**（样本 5.323 / 5.414 / 5.421）；**Δ = −1.53%**（< 3% 噪声阈值，3/3 配对偏快但幅度不足） |
| 结论 | **config_no_gain**（不采纳，current best 保持 baseline；按工单继续 P1 组合）。生成码依赖距离已 1→2，profile 显示 aic mean 3.911→3.583、fixpipe 1.017→0.955、aiv mean 4.358→4.213 µs，但 780m 仅 16/28 核活跃、AIV 尾段（max 4.68 µs）仍主导，整体中位改善未过 3% 门。 |

**候选 vs current best（Round 1，P0，同窗口交错 3 轮中位；`Task Duration(us)` 口径；数据来自 `perf_records.jsonl` 的 r1_p0 行与 `profiles/r1_p0/` 的 `PipeUtilization.csv`）**

| 轮次 / 分支 | workload | current best (µs) | 候选 (µs) | Δ | MBU (current best → 候选) | 关键 pipe（current best → 候选，µs） | AIC/AIV max（current best → 候选，µs） | L0 / 精度 | 结论 |
|---|---|---:|---:|---:|---|---|---|---|---|
| R1 P0 x1/y1 L0 双缓冲 | mamba2-780m-fp16 | 5.498 | 5.414 | −1.53% | 47.68% → 48.42% | aic mean 3.911→3.583；mte2 2.194→2.235；fixpipe 1.017→0.955；mte1 0.846→0.824；cube 0.776→0.776；aiv mean 4.358→4.213；mte3 1.215→1.216；vec 0.484→0.484 | aic max 4.273→3.995；aiv max 4.744→4.682 | all pass（9/8/4/10） | config_no_gain |

> 注：P0 的 3 轮独立窗口 `r1_p0` 作为该分支的裁决窗口（−1.53%，<3% ⇒ config_no_gain）；随后 P1 三臂窗口 `r2_p1` 中 P0 复测中位 5.396 µs（相对同窗口 base 5.758 µs 为 −6.29%），但该窗口基线中位偏高（5.758 vs 5.498/5.389），故 P0 状态仍按工单以 `r1_p0` 裁决窗口记为 config_no_gain。

### Round 2 — P1（组合）：`cvh/coh` UB 双缓冲 + `x1/y1` L0 双缓冲

| 项 | 内容 |
|---|---|
| 主要优化点 | 在 P0（`x1/y1` 双缓冲）基础上叠加 perf9 P0 的 `cvh/coh` UB 静态双缓冲（C1→`cvh0/coh0`、C2→`cvh1/coh1`、C3→`cvh0/coh0`、C4→`cvh1/coh1`），同时把 AIV 角块 epilogue 的 cvh/coh WAR 距离与 AIC 子块 MTE1→M 距离都从 1 拉到 2；无运行期奇偶索引、无手写跨核 flag，仍交给 InsertSync。`_corner_epilogue_simd` 复用未改，掩码/舍入语义逐位不变。目标：同时解除 AIV 侧 `cvh/coh` 串行与 AIC 侧 `x1/y1` 串行，观察组合是否超过单点。 |
| 分支 | `perf_opt/SSDChunkCouplingFwdOp_round2_p1.py`（sha `9b6aecaf…`，在 `p9_l0_double_buffer.py` 上运行 `_patch_p0_cvh_double_buffer.py` 生成，仅 row-panel 生效） |
| 编译/生成码核对 | `logs/phase0/compile_dump_p1.log`：编译成功；L0 布局/依赖与 P0 相同（偏移 0/32768/49152，100%，`M→MTE1` 距离 1→2、水位 4→3）；UB 27,648 B（`cvh0` 0、`cvh1` 8192、`coh0` 16384、`coh1` 20480）；V→FIX WAR wait 3→2 处、距离 1→2 角块，coh `MTE3→V` 距离 1→2 角块；event 最大 id 不变（MTE1→M 6、M→FIX 6、V→MTE3 6），intra 最大 21（低于基线 22），无高水位/`asc_lock`；half-panel/persistent 生成源码 sha 仍为 `a31309de…` / `ec1dbb94…`。 |
| 精度 | `--level all`：**L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff = 0.125`，`[PRECISION_PASS]`（`logs/r2/p1_precision_all.log`；最终文件复跑 `logs/r_final/final_precision_all.log` 同结果） |
| 实测（同窗口 3 臂交错 3 轮中位，`r2_p1`） | base **5.758 µs**（5.591 / 5.758 / 5.770）→ P0 **5.396 µs**（5.348 / 5.396 / 5.412）→ P1 组合 **5.141 µs**（5.136 / 5.141 / 5.235）；**P1 vs base Δ = −10.72%**，**P1 vs P0 Δ = −4.72%**（3/3 配对轮 P1 均快于 P0 与 base） |
| 结论 | **improved（candidate winner）**：组合 > P0 且 δ(vs base) ≥3%；按协议在最终窗口对全部 tune case 复核（见下）。 |

**候选 vs current best（Round 2，P1 组合，同窗口 3 臂交错 3 轮中位；`Task Duration(us)` 口径；数据来自 `perf_records.jsonl` 的 r2_p1 行与 `profiles/r2_p1/`；`*_0base` 的 r2 抓取有一次 `PipeUtilization` AIC time 计数器异常（2332 µs 量级，OpBasicInfo duration 5.758 µs 正常），pipe 中位剔除该异常抓取，T_op 仍用全部 3 样本）**

| 轮次 / 分支 | workload | current best (µs) | 候选 (µs) | Δ | MBU (current best → 候选) | 关键 pipe（current best → 候选，µs） | AIC/AIV max（current best → 候选，µs） | L0 / 精度 | 结论 |
|---|---|---:|---:|---:|---|---|---|---|---|
| R2 P1 cvh/coh + x1/y1 双缓冲 | mamba2-780m-fp16 | 5.758 | 5.141 | −10.72% | 45.53% → 50.99% | aic mean 3.904→3.553；mte2 2.192→2.193；fixpipe 1.015→0.905；mte1 0.837→0.838；cube 0.776→0.776；aiv mean 4.348→3.986；mte3 1.205→1.145；vec 0.484→0.487 | aic max 4.218→3.981；aiv max 4.700→4.458 | all pass（9/8/4/10） | candidate winner（vs P0 5.396 为 −4.72%） |

### 最终候选全量复核（`r_final`，final = P1 组合，sha `9b6aecaf…`）

最终件 `perf_opt/SSDChunkCouplingFwdOp.py` 逐字节等于 `SSDChunkCouplingFwdOp_round2_p1.py`（sha `9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d`）。因 P0/P1 只改 row-panel，half-panel（2p7b）与 persistent（grouped）源码函数体与生成源码逐字节等于基线（§0），并在 `r_final` 同窗口对最终件重新实测全部 3 个 tune workload：

| merged_candidate | kernel_id | workload_id | current best (µs) | merged/final (µs) | Δ | MBU (current best → final) | precision | 状态 |
|---|---|---|---:|---:|---:|---|---|---|
| final = P1 combo `9b6aecaf…` | `tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main` | mamba2-780m-fp16 | 5.389 | 5.132 | **−4.77%** | 48.64% → 51.08% | all pass | pass（显著快于基线；2 个独立窗口均为负向：r2 −10.72%、r_final −4.77%） |
| final = P1 combo `9b6aecaf…` | 同上 | mamba2-2p7b-bf16 | 7.448 | 7.294 | −2.07% | 70.39% → 71.88% | all pass | pass（half-panel 生成源码与基线同 sha `a31309de…`；差值属同二进制窗口噪声，无回退） |
| final = P1 combo `9b6aecaf…` | 同上 | mamba2-grouped-prefill-fp16 | 43.432 | 43.029 | −0.93% | 108.64% → 109.66% | all pass | pass（persistent 生成源码与基线同 sha `ec1dbb94…`；差值属同二进制窗口噪声，无回退） |

- 780m `r_final` 逐轮样本：base 5.477 / 5.389 / 5.324 → final 5.185 / 5.132 / 5.121（3/3 配对轮 final 均快于 base，配对差 −5.3% / −4.8% / −3.8%）；关键 pipe（3 样本中位）：aic mean 3.889→3.538、fixpipe 1.014→0.923、mte1 0.847→0.828、mte2 2.148→2.233、aiv mean 4.324→3.947、mte3 1.201→1.155、vec 0.484→0.487；AIC max 4.173→3.941；AIV max 4.632→4.402。
- 2p7b `r_final` 逐轮样本：base 7.483 / 7.448 / 7.412 → final 7.390 / 7.294 / 7.260；grouped：base 43.432 / 42.621 / 45.270 → final 42.368 / 43.029 / 44.269（均无回退）。
- smoke（Q=64，冻结 v3）：`ssd-chunk-coupling-smoke-fp16` / `ssd-chunk-coupling-smoke-bf16` 仅精度；最终件 `--level all` 的 L0-1/L0-2 通过（`max_diff=0.125`）。
- 合并后条件路径：无新增 Python factory / op / wrapper 分派；仅 `@T.prim_func` 内的 row-panel 缓冲静态双版本。

### Iteration Winner

- winner：**P1 组合（`cvh/coh` UB 双缓冲 + `x1/y1` L0 双缓冲）**，`perf_opt/SSDChunkCouplingFwdOp_round2_p1.py` / `perf_opt/SSDChunkCouplingFwdOp.py`，sha `9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d`
- reason：780m 同窗口交错 3 轮回中位显著优于基线（`r2_p1` −10.72% / `r_final` −4.77%，均 ≥3% 噪声阈值），且同窗口快于 P0（−4.72%）；2p7b/grouped 生成源码与基线逐字节相同、最终复测无回退。
- new_current_best：`perf_opt/SSDChunkCouplingFwdOp.py`（字节等于 P1 组合）
- rollback_branches：P0（`SSDChunkCouplingFwdOp_round1_p0.py`，config_no_gain）
- 预算使用：2/2（P0 + P1 组合）

## Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-780m-fp16 | 5.389 | 5.132 | final_r2_p1_cvh_x1y1_combo_9b6aecaf |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-2p7b-bf16 | 7.448 | 7.294 | final_r2_p1_cvh_x1y1_combo_9b6aecaf |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-grouped-prefill-fp16 | 43.432 | 43.029 | final_r2_p1_cvh_x1y1_combo_9b6aecaf |

- 上表时延与 `perf_records.jsonl` 的 `r_final` baseline/final 记录逐项一致（均来自同一最终候选 `final_r2_p1_cvh_x1y1_combo_9b6aecaf`，`final` 记录为各 workload 最终臂 3 样本中位抓取；其余 2 个最终臂样本记 `phase=candidate` 同候选）。
- 最终件精度：`--level all` L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`（`logs/r_final/final_precision_all.log`）；smoke 两例通过。
- 中止原因：**success**（780m 达到 >3% 噪声阈值的同窗口实测提升且 grouped/2p7b 无回退；预算 2/2 用尽但已产出 winner）。
- `perf_feedback.md` **未产出**：设计层双条件不满足（本轮为 row-panel 缓冲流水优化并取得 >3% 增益，非设计层天花板归因；780m 设计层天花板已由 perf3 留档）。

## 逐项结论（回答工单问题）

| 问题 | 结论 |
|---|---|
| **P0 x1/y1 L0 双缓冲 compile/codegen** | 编译成功；L0A/L0B 偏移 0/32768/49152，每侧 65,536/65,536 B（100%）；`M→MTE1` 依赖距离 1→2 子块、event 水位 4→3；intra 最大 22 与基线同；无容量墙/高水位/`asc_lock`；half-panel/persistent 生成源码 sha 仍为 `a31309de…`/`ec1dbb94…`。 |
| **P0 精度与实机 A/B** | `--level all` 全过（L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`）；`r1_p0` 同窗口交错 3 轮中位 base 5.498 → P0 5.414 µs（**−1.53%**，<3%）⇒ **config_no_gain**。 |
| **P1 组合 compile/codegen** | 编译成功；L0 同 P0（100%）；UB 27,648 B（`cvh0/cvh1/coh0/coh1` 双缓冲）；V→FIX WAR wait 3→2 处且距离 1→2 角块；coh MTE3→V 距离 1→2 角块；flag 最大 intra 21（< 基线 22）、无高水位/`asc_lock`；half-panel/persistent 生成源码逐字节不变。 |
| **P1 组合精度与实机 A/B** | `--level all` 全过（同 P0 计数，`max_diff=0.125`）；`r2_p1` 3 臂交错 3 轮中位 base 5.758 / P0 5.396 / P1 5.141 µs ⇒ **P1 vs base −10.72%、P1 vs P0 −4.72%**（3/3 配对轮同向）；**candidate winner**。 |
| **Final 全量复核（780m/2p7b/grouped）** | 780m 5.389→5.132 µs（**−4.77%**，MBU 48.64%→51.08%，3/3 配对同向）；2p7b 7.448→7.294 µs（−2.07%，生成源码同 sha，无回退）；grouped 43.432→43.029 µs（−0.93%，生成源码同 sha，无回退）；final sha `9b6aecaf…`；最终 `--level all` 全过、smoke 精度通过。 |
| **grouped / 2p7b 未变证据** | 源码函数体 sha 逐字节相同（persistent `1e1cf426d77d959e`、half-panel `99580966473c4cd4`、v3 `2e202b88fbcd0ca5`、dispatch `fdcf29896a3f0956`）；生成源码 sha 逐字节相同（persistent `ec1dbb94…`、half-panel `a31309de…`）；`r_final` 同窗口复测无回退。 |
| **未做 / 失败项** | 未手写跨核 flag/同步；未改 grouped/persistent 或 half-panel 函数体；未改乘法掩码、L0C 非零 origin、BL=64、split-K、四带、深度 2 预取、28 块半带/旧 c-band；未改部署 kernel、op、manifest、test、bench、wrapper；未产出 `perf_feedback.md`。失败项：无（P0 为 <3% config_no_gain，按工单非失败）。 |
| **异常记录** | `r2_p1` 窗口的 `r2_p1_wl1_r2_0base` 抓取中 `PipeUtilization.csv` 的 `aic_time(us)` 出现计数器异常（均值约 2141 µs、单行 2332 µs 量级，而 `OpBasicInfo.csv` duration 5.758 µs 与同窗口其它样本一致）；该抓取仅用于 T_op 中位，关键 pipe 统计剔除该异常样本（`summarize_profile.py` 过滤 aic/aiv >100 µs，清理后 n_pipe=2 for that base arm）。 |

## Skill Retrospective

| 现象 | 归因 | 证据 | 建议 |
|---|---|---|---|
| P0 单独（x1/y1 双缓冲）在专属窗口只有 −1.53%（<3%），但在 P0+P1 三臂窗口复测相对同窗口 base 为 −6.29%，而组合 P1 相对 P0 再 −4.72% | 780m 仅 16 核活跃且窗口漂移大（同文件基线在三个窗口 5.389 / 5.498 / 5.758）；单点小幅改善会被跨窗口噪声覆盖，必须同窗口多臂对比；AIV（cvh/coh）与 AIC（x1/y1）两条串行链同时解除后收益叠加可见 | `r1_p0` base 5.498→P0 5.414（−1.53%）；`r2_p1` base 5.758 / P0 5.396 / P1 5.141；`r_final` base 5.389→final 5.132（−4.77%）；`perf_records.jsonl` 33 行；`profiles/metrics_summary.json` | 对 780m 这类 <20 µs、16/28 核活跃小 shape，单点 <5% 的 buffer 双缓冲必须用同窗口 3 臂（base + 单点 + 组合）一次裁决，避免逐轮独立窗口误判 |
| 静态展开双版本 L0/UB 缓冲（无运行期索引、无手写 flag）由 InsertSync 生成距离 2 的 WAR 依赖，且 P0 占满 L0A/L0B 100% 仍可编译运行并过 L0/L1/L2/boundary | InsertSync 按 buffer 版本依赖生成 event，不依赖额外跨核 flag 种类；编译器只做容量上界检查；两版本静态交替让上一子块/角块与下一子块/角块读写重叠 | `profiles/codegen/p0/row_panel_src.py`（L0 偏移 0/32768/49152；M→MTE1 距离 2、水位 3）；`profiles/codegen/p1/row_panel_src.py`（UB 27,648 B；V→FIX WAR wait 3→2；intra 最大 21）；`logs/r2/p1_precision_all.log` | 可作为 P 类模式：Python 展开序列的静态双版本 L0/UB 缓冲，同时拉长 MTE1→M 与 FIX→AIV 的 WAR 距离且不抬 flag 水位；100% L0 占满在 N=128 单 K-block 场景可用但需实测验证 |
| 组合分支（跨两个单点）仍产生超过任一单点的收益（P1 5.141 vs P0 5.396 vs base 5.758） | AIC 载入/子块链与 AIV 角块 epilogue 链在 780m 上并列为两条串行约束，只解除一侧会被另一侧与尾核暴露吸收；两者同时解除后 max(aic, aiv) 下降 | 同上；`perf_records.jsonl` r2_p1 三臂行 | 对 mix 算子的"AIC 子块串行 + AIV epilogue 串行"应评估配对缓冲双版本组合，即使单点收益低于噪声门 |

### 价值点提案（vp_type + 证据三件套）

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **P：row-panel 静态展开双版本 L0A/L0B（x1/x1b、y1/y1b）+ 双版本 UB（cvh0/1、coh0/1）可由 InsertSync 自动生成 MTE1→M 距离 2 与 V→FIX WAR 距离 2，无手写 flag，L0 100% 可编译** | P | `profiles/codegen/p0/row_panel_src.py`（L0 偏移 0/32768/49152，M→MTE1 水位 4→3）；`profiles/codegen/p1/row_panel_src.py`（UB 27,648 B，V→FIX WAR 3→2，intra 21）；`logs/phase0/compile_dump_{p0,p1}.log` | `_patch_p1_l0_double_buffer.py` + `_patch_p0_cvh_double_buffer.py` + `compile_dump.py`（对 `baseline_deployed.py` 复现 P0，再叠加 cvh patch 复现 P1）；`SSDChunkCouplingFwdOp_round{1_p0,2_p1}.py` | TileLang ascend 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 2026-12-17 |
| **D：780m row-panel 静态双缓冲实测：x1/y1 单点 5.498→5.414 µs（−1.53%，config_no_gain）；cvh/coh+x1/y1 组合 5.758→5.141 µs（−10.72%，vs P0 −4.72%），final 窗口 5.389→5.132 µs（−4.77%，MBU 48.64%→51.08%）** | D | `perf_records.jsonl` r1_p0 / r2_p1 / r_final 行；`profiles/r1_p0/`、`profiles/r2_p1/`、`profiles/r_final/`；`profiles/metrics_summary.json`；`profiles/final_table.json` | `tri_runner.py --workload wl1 --rounds 3 --label r1_p0 --arms base=... p0=...`；`tri_runner.py --workload wl1 --rounds 3 --label r2_p1 --arms base=... p0=... p1=...`；`tri_runner.py --workload wl{1,2,3} --rounds 3 --label r_final --arms base=... final=...` | 同上 |
| **R：<20 µs 小 shape 的结构单点增益需用同窗口 3 臂（base+单点+组合）裁决，单点专属窗口易被窗口漂移吞没（同文件基线跨窗口 5.389/5.498/5.758）** | R | 三组同窗口基线中位与配对样本；`perf_records.jsonl`；`logs/r1/p0_tri_wl1.log`、`logs/r2/p1_tri_wl1.log`、`logs/r_final/final_tri_wl1.log` | `tri_runner.py` 多臂轮转顺序 + `--rounds 3` | 同上 |
| **C：SSDChunkCoupling 780m row-panel 双缓冲组合案例（perf10）** | C | 上述 D/P/R 条目的全部证据；`profiles/codegen/{base,p0,p1}/`；最终件 sha `9b6aecaf…` | `examples/ssd_chunk_coupling_perf10/perf_opt/`（`_patch_*.py`、`tri_runner.py`、`summarize_profile.py`、`make_records_perf10.py`） | 同上 |

> 写盘边界限定在 `examples/ssd_chunk_coupling_perf10/perf_opt/`，未直接追加到 `.agents/platforms/.../knowledge/*`；`tilelang-skill-evolver` 可原样登记。

## 工件与复现命令

- 最终：`perf_opt/SSDChunkCouplingFwdOp.py`（sha `9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d`）
- 分支与补丁：`SSDChunkCouplingFwdOp_round1_p0.py` / `_patch_p1_l0_double_buffer.py`；`SSDChunkCouplingFwdOp_round2_p1.py` / `_patch_p0_cvh_double_buffer.py`
- 工具：`compile_dump.py`（compile-only 生成码/哈希）、`tri_runner.py` / `bench_one.py`（同口径采集）、`summarize_profile.py`（profile 指标汇总）、`make_records_perf10.py`（从 OpBasicInfo.csv 生成 records/final_table/inventory）
- 记录与数据：`perf_records.jsonl`（33 行）、`workload_inventory.json`、`profiles/final_table.json`、`profiles/metrics_summary.json`、`profiles/r1_p0/`、`profiles/r2_p1/`、`profiles/r_final/`、`profiles/r1_p0_wl1.json`、`profiles/r2_p1_wl1.json`、`profiles/r_final_wl{1,2,3}.json`、`profiles/codegen/{base,p0,p1}/`
- 日志：`logs/phase0/compile_dump_{base,p0,p1}.log`；`logs/r1/{base_precision_L0,p0_precision_all,identity_check,p0_tri_wl1}.log`；`logs/r2/{p1_precision_all,p1_tri_wl1}.log`；`logs/r_final/{final_precision_all,final_tri_wl1,final_tri_wl2,final_tri_wl3,metrics_summary,make_records}.log`
- 复现（cwd=`examples/ssd_chunk_coupling_perf10`，先 `source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh` 并导出 `TILEOPS_TASK_DIR=$PWD TMPDIR=/workspace/tmp TMP=/workspace/tmp TEMP=/workspace/tmp`，采集前清 `/tmp/tileops_msprof_*`）：
  - `/workspace/venv-ascend950/bin/python3 perf_opt/_patch_p1_l0_double_buffer.py perf_opt/baseline_deployed.py perf_opt/SSDChunkCouplingFwdOp_round1_p0.py`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/_patch_p0_cvh_double_buffer.py perf_opt/SSDChunkCouplingFwdOp_round1_p0.py perf_opt/SSDChunkCouplingFwdOp_round2_p1.py`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/compile_dump.py perf_opt/SSDChunkCouplingFwdOp_round2_p1.py perf_opt/profiles/codegen/p1`
  - `/workspace/venv-ascend950/bin/python3 "$PWD/perf_opt/SSDChunkCouplingFwdOp_round1_p0.py" --level all`
  - `/workspace/venv-ascend950/bin/python3 "$PWD/perf_opt/SSDChunkCouplingFwdOp_round2_p1.py" --level all`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/tri_runner.py --workload wl1 --rounds 3 --label r1_p0 --arms base="$PWD/perf_opt/baseline_deployed.py" p0="$PWD/perf_opt/SSDChunkCouplingFwdOp_round1_p0.py" --json "$PWD/perf_opt/profiles/r1_p0_wl1.json"`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/tri_runner.py --workload wl1 --rounds 3 --label r2_p1 --arms base="$PWD/perf_opt/baseline_deployed.py" p0="$PWD/perf_opt/SSDChunkCouplingFwdOp_round1_p0.py" p1="$PWD/perf_opt/SSDChunkCouplingFwdOp_round2_p1.py" --json "$PWD/perf_opt/profiles/r2_p1_wl1.json"`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/tri_runner.py --workload wl{1,2,3} --rounds 3 --label r_final --arms base="$PWD/perf_opt/baseline_deployed.py" final="$PWD/perf_opt/SSDChunkCouplingFwdOp.py" --json "$PWD/perf_opt/profiles/r_final_wl{1,2,3}.json"`
  - `/workspace/venv-ascend950/bin/python3 "$PWD/perf_opt/SSDChunkCouplingFwdOp.py" --level all`

---

## 生产采纳（Post-Stage4，2026-12-17）

用户批准把 perf10 winner（`perf_opt/SSDChunkCouplingFwdOp.py`，sha `9b6aecaf…`）采纳到部署 kernel，并在生产路径（op → wrapper → kernel）上重跑正确性与单算子报告；本节只记录采纳证据，未改 op / manifest / test / bench / wrapper / 团队仓。

### 采纳覆盖与备份

| 类型 | 路径 | sha256 |
|---|---|---|
| 备份（被替换的部署生效件） | `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/history_version/_ssd_chunk_coupling_kernel_pre_perf10_combo.py` | `183d65c8ea2857660c2c05be385dffb97726f7d9ff151e7dd3b017872d3f5f2b` |
| 覆盖来源（Stage 4 最终件） | `examples/ssd_chunk_coupling_perf10/perf_opt/SSDChunkCouplingFwdOp.py` | `9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d` |
| **部署生效件（覆盖后）** | `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` | **`9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d`** |

- 覆盖前后 `sha256sum` 核对与 `cmp` 逐字节断言通过（`logs/prod_adopt/adopt_copy.log`：`CMP_OK_DEPLOYED_EQ_SOURCE`、`BACKUP_SHA_OK`、`DEPLOYED_SHA_OK`）；未新增其它部署文件。

### 回归

| 回归 | 结果 | 证据 |
|---|---|---|
| `pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q`（rc=0） | **8 passed, 4 deselected** | `logs/prod_adopt/pytest_mamba.log` |
| 部署件文件内精度 `--level all`（rc=0） | **L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]` | `logs/prod_adopt/deployed_precision_all.log` |

### 单算子生产报告（3 次顺序重跑，均 `status=passed`，`invalid=0`、`blocked=0`）

按团队仓「性能数据 ≥3 次取中位数」规范，在部署生效件 `9b6aecaf…` 上顺序重跑 3 次相同单算子生产 msprof 报告（每次前清 `/tmp/tileops_msprof_*`、`TMPDIR=/workspace/tmp`；3 个新 run 目录均保留，未覆盖已有报告）：

| 次序 | run-id | 路径（保留交付） |
|---|---|---|
| #1 | `20261217_024635_463301_SSDChunkCouplingFwdOp` | `examples/TileOPs/reports/tileops/20261217_024635_463301_SSDChunkCouplingFwdOp/` |
| #2 | `20261217_024840_778011_SSDChunkCouplingFwdOp` | `examples/TileOPs/reports/tileops/20261217_024840_778011_SSDChunkCouplingFwdOp/` |
| #3 | `20261217_024952_053878_SSDChunkCouplingFwdOp` | `examples/TileOPs/reports/tileops/20261217_024952_053878_SSDChunkCouplingFwdOp/` |

- **命令**：`TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd10 /workspace/venv-ascend950/bin/python3 -m tileops.reporting.cli run --op SSDChunkCouplingFwdOp --prof-mode msprof --pytest-arg=-k --pytest-arg=ssd_chunk_coupling`（cwd `examples/TileOPs`，单卡，三次串行）
- 三次均 correctness **8/8 passed**；`acceptance_summary` 均 `invalid=0`、`blocked=0`；`warnings=[]`；`profiler_valid=true` 3/3；`status=passed`；旧报告 `20261203_052906_725766_SSDChunkCouplingFwdOp` 未覆盖。
- 报告文件：每次目录含 `run.json`、`report.md`、`report.html`、`benchmark.json`、`benchmark.md`、`pytest/`、`artifacts/`。

**逐次逐 case 数值（t_op_us / MBU（mu_value，对 1.6 TB/s）/ MFU）**

| 次序 | mamba2-780m | mamba2-2p7b | mamba2-grouped-prefill |
|---|---|---|---|
| #1 | 5.214 / 50.28% / 6.81% | 7.524 / 69.68% / 9.44% | 44.372 / 106.34% / 14.40% |
| #2 | 5.101 / 51.39% / 6.96% | 7.277 / 72.05% / 9.76% | 42.273 / 111.62% / 15.12% |
| #3 | 5.151 / 50.89% / 6.89% | 7.338 / 71.45% / 9.68% | 47.535 / 99.27% / 13.45% |
| **3 次中位** | **5.151 / 50.89% / 6.89%** | **7.338 / 71.45% / 9.68%** | **44.372 / 106.34% / 14.40%** |

**3 次中位汇总（下次同步团队仓采用）**

| case | 中位 t_op_us | 中位 MBU | 中位 MFU | 中位达成带宽 | 三次 t_op 波动范围 |
|---|---:|---:|---:|---:|---|
| mamba2-780m | 5.151 | 50.89% | 6.89%（实测 ~7.0%，上限 13.5%） | 0.814 TB/s | 5.101–5.214（±1.1%） |
| mamba2-2p7b | 7.338 | 71.45% | 9.68%（实测 ~9.8%） | 1.143 TB/s | 7.277–7.524（±1.7%） |
| mamba2-grouped-prefill | 44.372 | **106.34%** | 14.40%（实测 ~14.7%） | 1.702 TB/s | 42.273–47.535（中位 −4.7%/+7.1%） |

- 3 case **算术平均 MBU**（中位值等权）= (50.89 + 71.45 + 106.34) / 3 = **76.23%**；**加权 MBU**（总字节 88,080,384 B / 总中位时延 56.861 µs，再除名义 1.6 TB/s）= **96.82%**。三次逐次对应值为：算术平均 75.43% / 78.35% / 73.87%，加权 96.39% / 100.73% / 91.71%。
- MFU 3/3 仍为 `failed`（`class=memory`，AI/balance 13.54% 上限），报告注记：`memory-bound: MFU is capped at AI/balance = 13.54% by HBM bandwidth`；grouped 在 #1（106.34%）与 #2（111.62%）带 `bandwidth-above-nominal-hbm(1.6): measured 1:1 mixed peak ~2.0-2.15 TB/s on this part (no L2 step in a 1.57x-L2 capacity sweep); not a defect` 注记（#3 为 99.27%，无此注记）。
- 与旧生产报告（`20261203_052906_725766`，部署基线 `183d65c8…`，单发：5.636 / 7.420 / 41.695 µs，MBU 46.51% / 70.66% / 113.17%）对比（新 3 次中位）：780m 5.636→5.151 µs（**−8.60%**，MBU 46.51%→50.89%）；2p7b 7.420→7.338 µs（**−1.11%**，MBU 70.66%→71.45%）；grouped 41.695→44.372 µs（**+6.42%**，MBU 113.17%→106.34%）。
- **grouped / 2p7b 是否无回退**：代码层无回退——half-panel 与 persistent 工厂源码和生成源码逐字节等于基线（`a31309de…` / `ec1dbb94…`，见 §0），部署件只改 row-panel；perf10 `r_final` 同窗口交错复核 2p7b 7.448→7.294 µs（−2.07%）、grouped 43.432→43.029 µs（−0.93%），无回退。2p7b 三次中位 7.338 µs 略快于旧报告（−1.1%）；grouped 三次 42.273–47.535 µs、中位 44.372 µs，较旧单发 41.695 µs 偏高 +6.42%，属已知跨窗口单发/整机波动（旧交付文档记录 grouped 跨窗口 41.2–45.6 µs、±5% 抖动；#3 单次 47.535 µs 高于旧文档上界，已如实记录），不构成代码回退。若需进一步压低 grouped 报告方差，需更严格控制窗口或增加样本数。

### perf_records.jsonl 回写

- 共追加 **9 行** `phase=merged`（3 次生产报告 × 3 个 tune case；由 `append_production_perf10.py` 从各次 `run.json` 生成；append-only，原 33 行未动，总 **42 行**）：`candidate_id=final_r2_p1_cvh_x1y1_combo_9b6aecaf`、`parent_id=baseline_deployed_183d65c8`、`round=4`、`artifact_path=…/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`、`artifact_sha256=9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d`、`l0_pass=true`、`msprof_raw_path` 指向对应报告 `artifacts/msprof/main_kernel_*`、`production_report=true`、`adoption_run=<对应 run-id>`、`kept_for_delivery="reports/tileops/<对应 run-id>/"`、`report_status=passed`、`duration_us` / `mbu_percent` / `mfu_percent` 取自各次 `run.json`（#1: 5.214 / 7.524 / 44.372002 µs，50.277 / 69.682 / 106.342%，6.81 / 9.438 / 14.404%；#2: 5.101 / 7.277 / 42.272999 µs，51.391 / 72.047 / 111.622%，6.961 / 9.759 / 15.119%；#3: 5.151 / 7.338 / 47.535 µs，50.892 / 71.448 / 99.266%，6.893 / 9.678 / 13.446%）、`acceptance_notes`（含 grouped 的 `bandwidth-above-nominal-hbm(1.6)` 注记）、`stage_breakdown_us={"main_kernel": t_op}`。
- 回写后 `statectl gate 4 --dir examples/ssd_chunk_coupling_perf10` 仍 `pass=true`。
- Raw logs：`logs/prod_adopt/adopt_copy.log`、`pytest_mamba.log`、`deployed_precision_all.log`、`report_run.log`、`report_run_2.log`、`report_run_3.log`、`append_records.log`、`append_records_2.log`、`append_records_3.log`。

### 遗留 / 失败项

- 无失败项（pytest rc=0、部署 `--level all` rc=0、3 次生产报告均 rc=0 / status=passed / invalid=0 / blocked=0 / correctness 8/8）。
- 遗留：无 GPU 对照（正式豁免的既有缺口）；`MBU` 分母仍为名义 1.6 TB/s（报告对 grouped >100% 的两次已加注混合读写峰值 ~2.0–2.15 TB/s 注记）；grouped 三次报告 42.273–47.535 µs 波动（中位 44.372 µs）相对旧单发 41.695 µs 偏高，属窗口/设备波动而非代码回退（persistent 生成源码逐字节未变）；如需进一步降低波动可增加样本数或做同窗口交错采数。
