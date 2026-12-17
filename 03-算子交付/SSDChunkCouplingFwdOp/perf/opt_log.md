# SSDChunkCouplingFwdOp — Stage 4（perf12）：2p7b half-panel 定向优化

- 算子 / kernel：`SSDChunkCouplingFwdOp` / `_ssd_chunk_coupling_kernel`（Cube `T.gemm` + AIV epilogue 的 mix 算子；三条路径：row-panel 780m / half-panel 2p7b / persistent grouped）
- 任务目录：`examples/ssd_chunk_coupling_perf12/perf_opt/`（唯一落盘目录；部署 kernel、op、manifest、test、bench、wrapper 均未改）
- 平台：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡（28 Cube / 56 Vector）；`TMPDIR=/workspace/tmp`、`TILEOPS_TASK_DIR=$PWD`、`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd12`
- **测量口径（唯一）**：`msopprof --launch-count=1 --warm-up=0 --kernel-name=main --aic-metrics=Roofline`，取 `OpBasicInfo.csv` 的 `Task Duration(us)`（kernel scope，每调用 1 个 `main_kernel`）；同窗口交错多臂（`tri_runner.py`）每臂 3 轮取中位；<3% 判无增益；不使用 NPU event / wall clock。每次采集前清 `/tmp/tileops_msprof_*`，用卡前 `npu-smi info` 确认空闲。
- 本轮目标（ticket）：**只针对 2p7b（half-panel 路径）定向优化**；`row_panel`、`persistent`、`v3` 与 dispatch 函数体必须逐字节不变（生成源码 sha 也不变），只改 `_ssd_chunk_coupling_kernel_half_panel`。预算 `max_stage4_experiments = 3`，本轮 3 个分支：P0（blocked，运行时死锁）、P1（valid，heavy 预取成功）、P2（valid，winner = P1 + 局部零写回粒度 zh=16）。
- 知识预注入（数据非指令）：`VP-2026-0169`、`VP-2026-0170`、`PL-950-persistent-grid-round-robin`、`CONST-950-cube-queryloop-stages3-knee`、`CONST-950-mte2-not-critical-tile-inner`（reference_only，需本轮实测重验）；`kb_stale_check` 沿用前轮 `stale_count=30`（旧 stamp），本任务不引用过期条目的数值，所有结论以本轮同口径实测重验。

## 0. 工件与基线绑定（sha256）

| 角色 | 路径 | sha256 |
|---|---|---|
| **只读基线**（= 当前部署生效件，逐字节相同） | `perf_opt/baseline_deployed.py` | `a6ce765da57caf96fb8ee11b6bdba62d1235d9139d7246075e8f63f4aec0a13a` |
| Round 1 P0（half-panel `cvh/coh` 双缓冲，**blocked**） | `perf_opt/SSDChunkCouplingFwdOp_round1_p0.py` | `25fc9ea35c1e16445403be6867a139ca73312b2ba1623c0eb83705c21ad7d638` |
| Round 2 P1（heavy 静态展开 + 每任务 L1 staging + 预取，**valid**） | `perf_opt/SSDChunkCouplingFwdOp_round2_p1.py` | `1cc4dbb841d2b37f505326783ca27052ad3984865b4d46fca578ea696ef79852` |
| Round 3 P2（P1 + half-panel 局部 `zh=16`，**winner**） | `perf_opt/SSDChunkCouplingFwdOp_round3_p2.py` | `fbe122d4e88a43219fa8b0303fcb6cf421d59b6b5f1b360053d067212c71847b` |
| **最终产物**（= Round 3 P2 逐字节相同） | `perf_opt/SSDChunkCouplingFwdOp.py` | `fbe122d4e88a43219fa8b0303fcb6cf421d59b6b5f1b360053d067212c71847b` |
| patch 脚本 | `_patch_p0_cvh_double_buffer.py` / `_patch_p1_half_panel_prefetch.py` / `_patch_p2_half_panel_zh16.py` | 对 baseline / round2_p1 分别逐字节生成对应分支 |

### 未变函数与生成源码同一性（AST 函数体 sha16 与生成源码 sha256）

| 工厂函数 | base 源码 sha16 | P0 | P1 | P2 / final | 生成源码 sha256（base / final） |
|---|---|---|---|---|---|
| `_ssd_chunk_coupling_kernel_v3` | `7a15ca5e4d06ed7d` | 同 | 同 | 同 | 未编译（smoke 走 v3） |
| `_ssd_chunk_coupling_kernel_row_panel`（780m） | `637d6ee80ff14f23` | 同 | 同 | 同 | `53d4d7107d2cead5f52b3c82bc4fe3a4a856d57a2eff765b76475606e8feb61d` / 同左 |
| `_ssd_chunk_coupling_kernel_half_panel`（2p7b） | `279d20245c009d23` | `34284dcc29f27ca6` | `4bb5bef0d71d72a7` | `7b16f5fd0ab948b4` | base `a31309de2562e8e87b3be5ee140738341c02346bfc3a6e1b4c6d56eb53935ec1` → P0 `451cf716...`；P1 `41e3a83537ae9f21e3238342fc21b18e9faeb28dd74301a907d6829f88ac940d`；P2/final `bd0b7d35aca2ae5bc84a3ad33404d88c245760dfc596631e40c4747d10aa4e46` |
| `_ssd_chunk_coupling_kernel_persistent`（grouped） | `0f9fcb8bb49aed1c` | 同 | 同 | 同 | `0e2c6b819bcb59a44ceb00a80f86f8fb0cd426f985a9a20c698668164c62308b` / 同左 |
| `_ssd_chunk_coupling_kernel`（dispatch） | `5dca2ad134d0e8ba` | 同 | 同 | 同 | — |

- 证据：`perf_opt/logs/r1/identity_check.log`、`r2/identity_check.log`、`r3/identity_check.log`、`r3/final_identity_check.log`；`profiles/codegen/{base,p0,p1,p2,final}/hashes.json`。
- 最终件 `row_panel=53d4d710…`、`persistent=0e2c6b81…` 与 baseline 逐字节相同 ⇒ 780m / grouped 的编译产物是同一对象，perf10 row-panel 组合双缓冲与 perf11 persistent 组合双缓冲完整保留、无代码回退。

## Phase 0：诊断（先于改核）

数据来源：baseline（`a6ce765d`）在 perf12 的 2p7b 3 轮基线采集 `profiles/base_wl2/base_wl2_wl2_r0_0base` 的 `PipeUtilization.csv`（28 block × cube/vector 行；T_op = 7.252 µs），以及 3 次生产报告与 perf11 记录交叉核对。

### Phase 0-A：2p7b 逐 block 分类（重块 3×band0 / 轻块 2 任务）

任务装箱（`panels=32, nb=28`）：`N3=8` 重块（bid 0–7，3×band0，384 KB = min-max 下界）、`N3..N3+B0REST` 8 个 lightA（bid 8–15，band0+band1，288 KB）、其余 12 个 lightB（bid 16–27，2×band1，320 KB）。

| 类别（块数） | aic mean / max (µs) | aic_mte2 | aic_fixpipe | aic_mte1 | aic_cube | aic_scalar | aiv mean / max (µs) | aiv_vec | aiv_mte3 | aiv_scalar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **heavy 3×band0 (8)** | 6.183 / 6.566 | **3.375** | 1.185 | 0.964 | 0.698 | 0.700 | 6.165 / 6.183 | 0.815 | **2.329** | 1.083 |
| lightA band0+band1 (8) | 4.874 / 5.453 | 2.503 | 1.029 | 0.862 | 0.776 | 0.901 | 5.130 / 5.141 | 0.484 | 1.427 | 0.932 |
| lightB 2×band1 (12) | 5.599 / 6.091 | 2.883 | 1.405 | 1.132 | 1.086 | 1.117 | 5.833 / 5.843 | 0.425 | 1.261 | 1.128 |

- **pipe 串行性**：heavy `mte2 3.375 + fix 1.185 + mte1 0.964 + cube 0.698 = 6.222 ≈ aic_time 6.183`，AIC 四条 pipe 几乎完全串行（无重叠、也几乎无等待空隙）；AIV 侧 `vec 0.815 + mte3 2.329 + scalar 1.083 < aiv_time 6.165`，AIV 主要时间在等 AIC FIX→V 交叉核 flag（aiv_time≈aic_time）。
- **每任务 / 每 band 类型反解**（线性分解 heavy=3·b0、lightB=2·b1、lightA=b1+b0，误差 <3%）：
  - band0 任务：`mte2 ≈ 1.125 µs`（读 64 KB → ~57 GB/s/核）、`fixpipe ≈ 0.395 µs`（l0c2ub 32 KB + l0c2gm 8 KB）、`mte1 ≈ 0.321 µs`、`cube ≈ 0.233 µs`；AIV `vec ≈ 0.272`、`mte3 ≈ 0.776 µs`（56 KB：角块 16 KB + 零写回 40 KB，每 AIV 14 条 store）。
  - band1 任务：`mte2 ≈ 1.44 µs`（读 96 KB）、`fixpipe ≈ 0.703 µs`（40 KB l0c2gm + 32 KB l0c2ub）、`mte1 ≈ 0.566 µs`、`cube ≈ 0.543 µs`；AIV `vec ≈ 0.213`、`mte3 ≈ 0.631 µs`（24 KB，每 AIV 6 条 store）。
- **判定**：7.25 µs 的 wall = 启动/收尾 ~0.68 µs + **重块（3×band0，max aic 6.57）**，不是 AIV 零写回单独主导，也不是固定 task 开销单独主导；重块墙是 **AIC 串行链（mte2 3.38 占 55%）**，且下一任务 MTE2 要等上一任务 MTE1 读完共用 L1（单 L1 输入集）。AIV 在 heavy 上 2.33 µs mte3 是次要墙（aiv_time 与 aic_time 几乎相等，尾部 ~0.0–0.5 µs）；零写回粒度虽非首因，但 store 指令多（每 AIV band0 14 条 / band1 6 条）在 AIC 被压短后会成为新墙。

### Phase 0-B：生成码同步/flag 水位（baseline half-panel `a31309de…`）

- 生成码 1938 行 / 114,567 B；`mte2_nd2nz=5`、`fixpipe_ub=4`、`fixpipe_gm=3`、`mte1_l0a/b=7/7`、`mmad=7`、`sync_notify/wait=54/54`、`intra_wait/arrive=12/12`、`asc_lock=0`；`if` 247 处（`r`、`w`、`bid` 的 `condval_*` 链在每个原语前重复求值）。
- 同步配对：AIC 每轮 `wait(PIPE_FIX,16/0)`、`wait(21/5)`、`wait(18/2)`，AIC 每轮 arrive `(FIX,6/22)`、`(4/20)`、`(3/19)`、`(1/17)`；AIV 每轮 arrive `(V,5)`、`(2)`、`(0)`（init 另有 arrive 0），AIV 每轮 wait `(V,6)`、`(4)`、`(3)`、`(1)`。MTE3↔V 事件 id 0–3 / V→MTE3 0–6；intra 最大 id 22（无溢出、无 `asc_lock`）。
- **关键代码结构事实**：每个任务前半/后半（band0/band1）共用同一 L1 输入集（`cl1a/bl1a` 或 `cl1b/bl1a/bl1b`）；`T.copy` 输入在任务开头发出，但 MTE1→MTE2 event 使下个任务 `T.copy` 等到本任务 MTE1 读完 L1；这就是 heavy 3 任务 `mte2` 无法与 `fix/mte1/cube` 重叠的结构原因。另：两个 band 分支被编译为按条件重复守卫（每原语前 `condval_*` 重算），aic_scalar 0.70–1.12 µs、aiv_scalar 0.93–1.13 µs。

### Phase 0-C：P0 结构探针（先 compile-only，不跑设备以外假设）

- P0 patch（仅 `cvh/coh` 静态双缓冲 `cvh0/coh0`、`cvh1/coh1`，按 band 内角块交替；不动 `x1/y1`）编译成功：half-panel 生成源码 `451cf716…`（115,296 B），UB 27,648 B，L0 仍 75%（49,152/65,536 B/侧，未满 100%），event 最大 19，`asc_lock=0`；`row_panel`/`persistent` 生成源码不变。
- 但设备执行 `--level all` 在 L0-5（2p7b bf16）报 `RuntimeError: npuSynchronizeDevice ... device error type 3, error code is 507015`（plog: `timeout or trap error`, subErrType 0x4 = 死锁超时）。隔离探针：**仅 `cvh` 双缓冲（`cvh0/coh`）正常运行**；**仅 `coh` 双缓冲（`cvh/coh0/coh1`）同样死锁**；交换 band1 角块交替顺序仍死锁。生成码证据：`coh` 双缓冲改变了 InsertSync 的 MTE3↔V 同步方案（init notify 4 个 event id 0–3，跨任务 wait/notify 0/1/2 移到任务边界，band0 的 event 3 wait/notify 留在 band0 分支），与 base 的 4 路 intra 协议组合时生成码出现无法自行推进的等待（Detail 见 Round 1）。
- 结论：P0 按工单形态（仅 `cvh/coh` UB 双缓冲、不动 `x1/y1`）在当前 TileLang 0.1.15 / CANN 9.2.1 下被 **InsertSync / 同步编排出死锁** 阻塞；perf11 的 P0 组合（同时双缓冲 `x1/y1`）之所以能跑，是因为它把 intra 协议压缩为 2 路（1/0）而绕开了该组合，但那正是 perf11 已证伪的 +5.25% 回归方向。按预算不重复该方向。

## Phase 1：基线性能采集（只读基线 `a6ce765d`）

`workload_inventory.json`：3 个 tune（`mamba2-780m-fp16` / `mamba2-2p7b-bf16` / `mamba2-grouped-prefill-fp16`）+ 2 个 smoke（`ssd-chunk-coupling-smoke-{fp16,bf16}`，Q=64、2 面板、冻结 v3，只做精度）。基线为本轮新采（`profiles/base_wl{1,2,3}/`，`base_wl*.log`）：

| kernel_id | workload_id | candidate_id | captured_op_name | Task Duration(us)（3 样本中位） | profile_status | raw_profile_dir | command |
|---|---|---|---:|---|---|---|---|
| `tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main` | mamba2-780m-fp16 | baseline_deployed_a6ce765d | main_kernel | **5.137**（样本 5.121/5.137/5.146） | valid | `profiles/base_wl1/base_wl1_wl1_r*` | `tri_runner.py --workload wl1 --rounds 3 --arms base=baseline_deployed.py` |
| 同上 | mamba2-2p7b-bf16 | baseline_deployed_a6ce765d | main_kernel | **7.252**（7.223/7.252/7.273） | valid | `profiles/base_wl2/base_wl2_wl2_r*` | `tri_runner.py --workload wl2 --rounds 3 --arms base=baseline_deployed.py` |
| 同上 | mamba2-grouped-prefill-fp16 | baseline_deployed_a6ce765d | main_kernel | **39.107**（37.856/39.107/39.437） | valid | `profiles/base_wl3/base_wl3_wl3_r*` | `tri_runner.py --workload wl3 --rounds 3 --arms base=baseline_deployed.py` |

- 排序理由：2p7b 是唯一目标 workload（half-panel，重块 AIC 串行链 mte2 主导 + AIV 零写回粒度）；780m/grouped 函数体与生成源码本轮逐字节不变，只作最终非回退复核。smoke 只做最终精度（`--level all` 的 L0-1/L0-2）。
- 设计估算 vs 实测偏差（D-2 回填）：本轮任务目录无 `DESIGN.md`（`design_md_path` 指向的 perf12 目录下无该文件），设计期估算沿用 perf11 记录（wl1 ≈ 2.6 µs / wl2 ≈ 5.2 µs / wl3 ≈ 44.6 µs，未实测假设 1.6 TB/s），与本轮 baseline 中位 5.137 / 7.252 / 39.107 µs 的偏差分别为 1.98× / 1.39× / 0.88×；2p7b 失准来自重块 AIC 串行链与 28 核波次量化（16–32 面板小 shape），非设计层双条件，故不产出 `perf_feedback.md`。

## Phase 2：Iteration Log

### Round 1 — P0（target = 2p7b）：half-panel `cvh/coh` UB 静态双缓冲（仅 UB，不动 `x1/y1`）

| 项 | 内容 |
|---|---|
| 现象（改前 profile） | 见 Phase 0-A：重块 3×band0 AIC 串行链 mte2 3.375 + fix 1.185 + mte1 0.964 + cube 0.698 ≈ aic 6.183；AIV mte3 2.329；half-panel 生成码单 `cvh/coh` + 单 `x1/y1`。 |
| 主要优化点 | 只改 `_ssd_chunk_coupling_kernel_half_panel`：`cvh/coh` 静态双版本（`cvh0/coh0`、`cvh1/coh1`，两个 band 分支内角块静态交替），不双缓冲 `x1/y1`（避免 perf11 的 100% L0 / MTE2 恶化）；无运行期索引、无手写 flag。 |
| 分支 | `SSDChunkCouplingFwdOp_round1_p0.py`（sha `25fc9ea3…`；`_patch_p0_cvh_double_buffer.py` 对 baseline 复现生成） |
| 编译/生成码核对 | 成功；half-panel 生成源码 `451cf716…`（115,296 B），UB 27,648 B，L0 75%，event 最大 19，intra 最大 21，`asc_lock=0`；`row_panel` `53d4d710…`、`persistent` `0e2c6b81…` 逐字节不变（`logs/phase0/compile_dump_p0.log`）。 |
| 精度 | `--level all`：L0-1..L0-4 PASS，**L0-5 mamba2-2p7b-bf16 FAIL（RuntimeError device error type 3 / code 507015，aicore exception timeout or trap）**，后续 L0-6.. 因 context abort 失败（`logs/r1/p0_precision_all.log`）。 |
| 诊断隔离 | 额外 compile-only/设备探针（不写 perf_records）：仅 `cvh` 双缓冲正常跑完 2p7b；仅 `coh` 双缓冲同样超时死锁；band1 角块交替顺序交换仍死锁。生成码对比显示 `coh` 双缓冲触发 InsertSync 的新 MTE3↔V 跨任务事件方案（init 4 个 notify、任务边界 wait/notify 0/1/2/3 + 非 band0 遗漏等），与 base 4 路 intra 协议组合后形成死锁等待。 |
| 结论 | **blocked（运行时死锁，无有效性能 profile）**：不写入 `perf_records.jsonl`（blocked 分支契约）；current best 保持 baseline。按工单转 P1。 |

**候选 vs current best（Round 1，P0；对比表；数据来自 `logs/r1/p0_precision_all.log`、`profiles/codegen/p0/`）**

| 轮次 / 分支 | workload | current best (µs) | 候选 (µs) | Δ | MBU (current best → 候选) | 关键 pipe（current best → 候选，µs） | AIC/AIV max（current best → 候选，µs） | L0 / 精度 | 结论 |
|---|---|---:|---:|---:|---|---|---|---|---|
| R1 P0 half-panel 仅 `cvh/coh` 双缓冲 | mamba2-2p7b-bf16 | 7.252 | blocked（无有效 profile） | — | 71.0% → — | 生成码：UB 27,648 B，L0A/L0B 75%，intra 最大 21，`asc_lock=0`；设备端 `coh` 双缓冲组合超时死锁（507015） | — | L0-5 运行时失败（L0-1..4 pass） | blocked（InsertSync 生成同步死锁；不写 perf_records） |

- 机制判读：仅 `cvh`（无 `coh`）双缓冲可运行，说明死锁来自 `coh`（UB→GM 双缓冲）触发的跨任务 MTE3↔V 事件编排与运行时 band 分支组合；perf11 P0 同时双缓冲 `x1/y1` 时 intra 协议变成 2 路（1/0）才可跑，但那正是已实测 +5.25% 的回归形态（`aic_mte2` 2.790→3.116）。因此本形态在当前编译器下不可用，回滚并记录 blocked。
- 未变检查：P0 只改 half-panel；`row_panel`/`persistent` 生成源码与 baseline 逐字节相同；无跨 case 回退（未采纳）。

### Round 2 — P1（target = 2p7b）：重块静态展开 + 每任务 L1 staging + MTE2 预取

| 项 | 内容 |
|---|---|
| 现象（改前 profile） | Phase 0-A：重块 3×band0 AIC 串行链（mte2 3.375 + fix 1.185 + mte1 0.964 + cube 0.698 ≈ 6.22）；单 L1 输入集使任务 n+1 的 MTE2 等任务 n 的 MTE1 读完 L1。 |
| 主要优化点 | **跨任务 MTE2 预取 / 输入 staging**：对脏重块（`bid < N3`）静态展开 3 个 band0 任务，为每个任务分配独立 L1 输入槽（`cl1_t/blA_t`，6×32 KB = 192 KB；light 路径保留原 4×32 KB，合计 320/512 KB），将 6 条 `gm2l1_nd2nz` 全部 hoist 到块开头，MTE2 在 MTE1/M/FIX/AIV 处理 task0 时继续搬 task1/2；light 路径（band0+band1 2 任务循环）语义逐字不变。未合并 band1 B 双拷贝、未动 x1/y1/cvh/coh/zh。 |
| 分支 | `SSDChunkCouplingFwdOp_round2_p1.py`（sha `1cc4dbb8…`；`_patch_p1_half_panel_prefetch.py` 对 baseline 生成） |
| 编译/生成码核对 | 成功（`logs/phase0/compile_dump_p1.log`）；half-panel 生成源码 `41e3a835…`（210,206 B）；首次尝试把 light 也静态展开为 3+2+2=7 个 band body 时编译失败：`Ascend AutoSchedule cannot allocate 1 contiguous cross-core flag slots ... (insert_sync.cc:1993)`（跨核 flag 槽耗尽），故改为仅 heavy 静态展开（5 个 band body）。生成码含该工具链拆分警告：intra-core flag 高水位 `FIX_M=10 / MTE1_M=12 / MTE2_MTE1=11 / M_FIX=16 / M_MTE1=10 / V_MTE3=16` 超过 8，`RewriteFlagToBuf` 将超出 flag 块溢出为 `asc_lock/asc_unlock`（54/54 处），无 `asc_lock` 配对缺失；L1 320 KB（≤512 KB），UB 15,360 B，L0 75%；`row_panel`/`persistent` 生成源码不变。 |
| 精度 | `--level all`：**L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]`（`logs/r2/p1_precision_all.log`） |
| 实测（同窗口交错 3 轮中位，`r2_p1` wl2） | base **7.381**（7.041/7.381/7.742）→ P1 **6.861**（6.861/6.749/7.541）；Δ = **−7.05%**（配对 2/3 更快）；补充窗口 `r3_p2` 7.489→7.149（−4.54%，2/3）；`r3_p2_b` 7.495→7.406（−1.19%，3/3）；合并 9 配对 7/9 同向、中位 7.489→7.153（**−4.49%**）。 |
| 结论 | **improved（candidate，随后被 P2 超过）**：重块 AIC mean 5.83→4.69、max 6.23→5.18，mte2 3.00→1.95（与 fixpipe/mte1/cube 重叠，不再串行）；`--level all` 全过。按工单在 P1 基础上做 P2 单变量 |

**候选 vs current best（Round 2，P1；数据来自 `perf_records.jsonl` 的 r2_p1/r3_p2/r3_p2_b 行与 `profiles/r2_p1/`、`profiles/r3_p2/` 的 `PipeUtilization.csv`；pipe 取同窗口 r2_p1 r0 的 heavy 块均值）**

| 轮次 / 分支 | workload | current best (µs) | 候选 (µs) | Δ | MBU (current best → 候选) | 关键 pipe（current best → 候选，µs） | AIC/AIV max（current best → 候选，µs） | L0 / 精度 | 结论 |
|---|---|---:|---:|---:|---|---|---|---|---|
| R2 P1 heavy 静态展开 + L1 staging + MTE2 预取 | mamba2-2p7b-bf16 | 7.381（r2_p1 窗口） | 6.861 | **−7.05%** | 71.03% → 76.42% | heavy：aic mean 5.832→4.693；mte2 **2.999→1.948**；mte1 0.983→1.002；cube 0.698→0.698；fix 1.151→1.622（忙时上升=与 MTE2 重叠）；aic scalar 0.710→1.397；aiv mean 5.816→5.307；vec 0.815→0.815；mte3 2.181→2.217；lightB（代码未变）：aic 5.578→4.954，lightA 5.091→4.995 | heavy aic max 6.227→5.178；aiv max 6.227→5.747 | all pass（9/8/4/10，max_diff=0.125） | improved / candidate |

- 机制判读：6 条 nd2nz 在块首连续发出（`profiles/codegen/p1/half_panel_src.py` 1165–1193 行），MTE2 与后续 MTE1/M/FIX 重叠：heavy aic_mte2 2.999→1.948 µs（-35%），fixpipe 忙时反升说明 overlap 生效；heavy aiv_max 降到 5.75 µs 后与 light 块（未改）接近，AIV 成为新的尾段。`asc_lock` 溢出是 intra-core flag 高水位 >8 的 `RewriteFlagToBuf` spill（54 对），所有精度层通过，属编译器已知降级路径（见复盘）。
- 未变检查：只改 half-panel；`row_panel`/`persistent` 生成源码 `53d4d710…`/`0e2c6b81…` 逐字节不变；`--level all` 全过。

### Round 3 — P2（target = 2p7b）：P1 + half-panel 局部零写回粒度 `zh=16`

| 项 | 内容 |
|---|---|
| 现象（改前 profile，P1 后） | P1 后 heavy AIC max 降至 5.18 µs，墙移到 AIV（heavy aiv max 5.75 µs，light aiv max 5.65 µs）；AIV heavy vec 0.815、mte3 2.22 µs。零写回每 AIV 在 band0 为 14 条 store（2 角块 + 12 零写回：zc 4×1 KB + zq 8×2 KB），band1 为 6 条（2+4）；小 store 指令数多。 |
| 主要优化点 | 只改 half-panel 函数内局部 `zh = TUNED_ZERO_SLICE` → `zh = 16`：零缓冲行数 8→16，零写回指令数减半（band0 12→6、band1 4→2），单条 burst 翻倍；SIMT fill 字节数 2×（UB 15,360→18,432 B，远小于 248 KB）；不动全局 `TUNED_ZERO_SLICE`（row/persistent 生成源码不变）。 |
| 分支 | `SSDChunkCouplingFwdOp_round3_p2.py`（sha `fbe122d4…`；`_patch_p2_half_panel_zh16.py` 对 round2_p1 生成） |
| 编译/生成码核对 | 成功（`logs/phase0/compile_dump_p2.log`）；half-panel 生成源码 `bd0b7d35…`（210,640 B）；zero-store 循环次数 4/8→2/4（9 组 `for z` 均减半），`ub2gm=19` 不变（静态代码数，循环 trip 减半），`asc_lock=54/54` 同 P1（同样 intra-core flag 高水位溢出），L1 320 KB、L0 75%、UB 18,432 B；`row_panel`/`persistent` 生成源码逐字节不变。 |
| 精度 | `--level all`：**L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]`（`logs/r3/p2_precision_all.log`；最终文件复跑同结果 `logs/r3/final_precision_all.log`） |
| 实测（同窗口交错 3 轮中位，wl2） | 窗口 `r3_p2`（3 臂 base/p1/p2）：base 7.489 / p1 7.149 / **p2 7.010**（vs base **−6.40%**，3/3 配对同向；vs p1 −1.94%，2/3 p2 更快）；窗口 `r3_p2_b`：base 7.495 / p1 7.406 / **p2 7.191**（vs base **−4.06%**，3/3；vs p1 −2.90%，1/3）；最终窗口 `r_final`：base 7.505 / **final 7.177**（vs base **−4.37%**，2/3）；合并三窗口 9 配对 base→p2/final **8/9 同向更快**，中位 7.495→7.177（**−4.24%**）；两窗口 medians p2 均低于 p1（7.010<7.149、7.191<7.406）。 |
| 结论 | **improved（winner）**：2p7b 达到 >3% 且跨 3 窗口一致（−6.40% / −4.06% / −4.37%，8/9 配对同向），`--level all` 全过；P2 相对 P1 中位再降 ~1.9–2.9%（配对 3/6，弱正向，按“同 workload 平台时延最低 + 跨窗口中位一致”选为 winner 并合并为最终件）。 |

**候选 vs current best（Round 3，P2；数据来自 `perf_records.jsonl` 的 r3_p2/r3_p2_b/r_final 行与 `profiles/r3_p2/`、`r3_p2_b/`、`r_final/` 的 `PipeUtilization.csv`；注：`r3_p2_wl2_r0_2p2` 的 PipeUtilization.csv `aic_time` 出现 1826–3385 µs 的 profiler 计数异常（同目录 OpBasicInfo Task Duration 7.488 µs 正常，后续 r1/r2 正常），该 capture 的 pipe 数据判 invalid 不用于 pipe 判读；Task Duration 记录仍有效）**

| 轮次 / 分支 | workload | current best (µs) | 候选 (µs) | Δ | MBU (current best → 候选) | 关键 pipe（current best → 候选，µs） | AIC/AIV max（current best → 候选，µs） | L0 / 精度 | 结论 |
|---|---|---:|---:|---:|---|---|---|---|---|
| R3 P2 P1 + `zh=16` 零写回粒度 | mamba2-2p7b-bf16 | 7.149（r3_p2 窗口 P1） | 7.010 | **−1.94%**（vs base −6.40%） | 73.34% → 74.79%（vs base 70.01%→74.79%） | 生成码零写回循环 trip 4/8→2/4；P1→P2（r3_p2 r1/r2 有效 capture）：heavy vec 0.81→0.91（fill 2×），mte3 2.09–2.23→2.01–2.29（噪声内），aiv max 5.12–5.60→5.62–5.71；最终窗口 heavy：aic mean 6.38→4.63、mte2 3.40→2.43、fix 1.23→1.41、aiv max 6.86→5.55、mte3 2.46→2.14；light 路径代码未变（生成源码 light 循环同 P1） | 最终窗口 heavy aic max 6.82→5.30、aiv max 6.86→5.55 | all pass（9/8/4/10，max_diff=0.125） | **improved / winner** |

- 机制判读：P2 在 P1 预取基础上把零写回 store 指令数减半（band0 每 AIV 12→6，band1 4→2），但 SIMT fill 字节翻倍（heavy vec 0.81→0.91 µs），两者相抵后中位收益 ~2%（同窗口 P1=7.149/7.406 vs P2=7.010/7.191），跨窗口对 baseline 稳定 −4%~−6.4%。相比 P1，P2 的 pipe 指标差异落在窗口噪声内；按平台时延中位与 8/9 配对同向选择 P2 为最终件，并在最终窗口复测确认。
- 未变检查：只改 half-panel；`row_panel`/`persistent` 生成源码 `53d4d710…`/`0e2c6b81…` 逐字节不变；`--level all` 全过。

## Final Summary

### 最终候选与收束

- 最终件 `perf_opt/SSDChunkCouplingFwdOp.py` 逐字节等于 Round 3 P2（sha `fbe122d4e88a43219fa8b0303fcb6cf421d59b6b5f1b360053d067212c71847b`）：= baseline `a6ce765d…` + half-panel 函数体的（heavy 块静态展开 + 每任务 L1 staging + MTE2 预取 + 局部 zh=16）。
- 最终件 compile/codegen：`row_panel=53d4d710…`（= baseline）、`persistent=0e2c6b81…`（= baseline）、`half_panel=bd0b7d35…`（改）（`profiles/codegen/final/hashes.json`，`logs/phase0/compile_dump_final.log`）；AST 核对仅 `_ssd_chunk_coupling_kernel_half_panel` 变化，`v3`/`row_panel`/`persistent`/dispatch 与 baseline 逐字节相同（`logs/r3/final_identity_check.log`）。
- 最终件精度：`--level all` **L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]`（`logs/r3/final_precision_all.log`；smoke L0-1/L0-2 通过）。

### Final Performance Test Data

（最终窗口 `r_final`，最终文件上同窗口 3 轮交错 base vs final）

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-780m-fp16 | 5.107 | 5.069 | final_r3_p2_half_panel_prefetch_zh16 |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-2p7b-bf16 | 7.505 | 7.177 | final_r3_p2_half_panel_prefetch_zh16 |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-grouped-prefill-fp16 | 38.998 | 37.682 | final_r3_p2_half_panel_prefetch_zh16 |

- 上表 baseline_us / final_us 为 `profiles/final_table.json` 的同窗口 3 样本中位（均来自 `r_final` 窗口：base 3 样本、final 3 样本；逐样本与 raw_profile_dir 见 `final_table.json`）。`phase=final` 记录每个工作负载恰一条（wl1 5.069 / wl2 7.177 / wl3 37.682 µs，均在最终文件上测得，artifact_path/sha 与最终件一致）；其余 final 臂样本记 `phase=candidate`（同 candidate_id）。`perf_records.jsonl` 共 51 行（append-only，逐采集一行；blocked P0 未写入）。
- 2p7b 跨 3 个独立窗口的最终确认（每窗口 3 轮交错，均在最终 P2 字节上）：

| 窗口 | base (µs) | final (µs) | Δ | 配对同向 | 备注 |
|---|---:|---:|---:|---|---|
| `r3_p2` | 7.489 | 7.010 | **−6.40%** | 3/3 | 3 臂 base/p1/p2 同窗 |
| `r3_p2_b` | 7.495 | 7.191 | **−4.06%** | 3/3 | 3 臂 base/p1/p2 同窗 |
| `r_final` | 7.505 | 7.177 | **−4.37%** | 2/3 | 1 个配对点 7.582→7.606 (+0.3%) 为窗口噪声 |
| 合并 | 7.495 | 7.177 | **−4.24%** | **8/9** | 样本：base 7.177–8.009，final 6.826–7.606 |

- 780m / grouped 的最终输出路径生成源码与 baseline 逐字节相同（`53d4d710…` / `0e2c6b81…`），实测 Δ −0.74% / −3.37% 属跨窗口漂移（代码未变、无回退；grouped 的窗口内 3/3 更快也仅是窗口噪声，不作为代码收益）。
- smoke 排除：`ssd-chunk-coupling-smoke-{fp16,bf16}`（Q=64、2 面板、冻结 v3）不采集性能，最终 `--level all` 的 L0-1/L0-2 通过（`precision_pass=true`）。
- 中止原因：**success**（2p7b 取得跨 3 窗口一致 >3% 提升、8/9 配对同向，`--level all` 全过；780m/grouped 生成源码逐字节不变、无代码回退；P0 blocked 留证）。
- `perf_feedback.md` **未产出**：设计层双条件不满足（2p7b 墙已通过核内预取与任务内调度改善并达到 -4%~-6%，非设计层天花板归因；无 `DESIGN.md` 且无 >2x 结构性缺口证据）。

## 逐项结论（回答工单问题）

| 问题 | 结论 |
|---|---|
| **Phase 0 2p7b 诊断** | 重块（3×band0）aic 6.18 (max 6.57) = mte2 3.375 + fix 1.185 + mte1 0.964 + cube 0.698 几乎完全串行；aiv 6.17（vec 0.815, mte3 2.329），等 AIC；轻块 lightA aic 4.87 / lightB aic 5.60。每任务反解：band0 mte2 1.125 / fix 0.395 / mte1 0.321 / cube 0.233；band1 mte2 1.44 / fix 0.703 / mte1 0.566 / cube 0.543；AIV band0 mte3 0.776 / band1 0.631。7.25 µs 墙 = 重块 AIC 串行链（单 L1 输入集导致跨任务 MTE2 等 MTE1 读完）+ ~0.68 µs 启动；AIV 零写回粒度是 P1 压短 AIC 后的次级墙。生成码 54/54 sync、12/12 intra、最大 intra id 22、无 asc_lock；band 分支的 condval 链在每个原语重复。 |
| **P0 compile/codegen** | 编译成功；half-panel 生成源码 `451cf716…`（115,296 B），UB 27,648 B，L0 75%（未满 100%），event 最大 19，`asc_lock=0`；row/persistent 生成源码逐字节不变。 |
| **P0 精度与 A/B** | blocked：`--level all` L0-5 设备端超时死锁（error 507015，plog `timeout or trap error`）；隔离探针显示仅 `cvh` 双缓冲可运行、仅 `coh` 双缓冲同样死锁（交换 band1 交替顺序仍死锁）；无有效 profile，不写 perf_records，回滚。 |
| **P1 compile/codegen** | 成功（首次 7-body 全静态展开因跨核 flag 槽耗尽编译失败：`insert_sync.cc:1993 cross_core_base=-1`；改为仅 heavy 静态展开 + light 原循环）；half-panel 生成源码 `41e3a835…`（210,206 B）；L1 320/512 KB，L0 75%，UB 15,360 B；`asc_lock=54/54`（intra-core flag 水位 >8 的 RewriteFlagToBuf spill），6 条 nd2nz hoist 到块首；row/persistent 生成源码逐字节不变。 |
| **P1 精度与 A/B** | `--level all` 全过（9/8/4/10，max_diff=0.125）；wl2 同窗口 `r2_p1` 7.381→6.861（−7.05%，2/3），`r3_p2` 7.489→7.149（−4.54%，2/3），`r3_p2_b` 7.495→7.406（−1.19%，3/3），合并 −4.49%（7/9 配对同向）；heavy aic mean 5.83→4.69、mte2 3.00→1.95（预取与计算重叠生效）。 |
| **P2 compile/codegen** | 成功；half-panel 生成源码 `bd0b7d35…`（210,640 B）；局部 `zh=16`，零写回循环 trip 4/8→2/4，UB 18,432 B，L1 320 KB，L0 75%，`asc_lock=54/54` 同 P1；row/persistent 生成源码逐字节不变。 |
| **P2 精度与 A/B** | `--level all` 全过（9/8/4/10，max_diff=0.125）；wl2 同窗口：`r3_p2` 7.489→7.010（−6.40%，3/3 配对），`r3_p2_b` 7.495→7.191（−4.06%，3/3），`r_final` 7.505→7.177（−4.37%，2/3），合并 −4.24%（8/9 配对同向）；两窗口 medians 均低于 P1（7.010<7.149、7.191<7.406）⇒ **winner**。 |
| **Final 全量复核** | 最终件 = P2（`fbe122d4…`）；`r_final` 窗口：wl1 5.107→5.069（−0.74%，row_panel 生成源码同 sha）、wl2 7.505→7.177（−4.37%，8/9 跨窗口配对同向）、wl3 38.998→37.682（−3.37%，persistent 生成源码同 sha，窗口噪声）；`--level all` 全过、smoke 通过。 |
| **未变函数证据** | 最终件 AST 函数体 sha（`logs/r3/final_identity_check.log`）：`v3 7a15ca5e4d06ed7d`、`row_panel 637d6ee80ff14f23`、`persistent 0f9fcb8bb49aed1c`、`dispatch 5dca2ad134d0e8ba` 与 baseline 逐字节相同；只有 `_ssd_chunk_coupling_kernel_half_panel` 变化（`279d20245c009d23`→`7b16f5fd0ab948b4`）。生成源码 sha：`row_panel 53d4d710…`、`persistent 0e2c6b81…` 与 baseline 逐字节相同；只有 `half_panel` 变化（`a31309de…`→`bd0b7d35…`）。 |
| **未做 / 失败项** | 失败/阻塞项：P0 `cvh/coh` UB 双缓冲 → InsertSync 生成同步死锁（507015，L0-5 失败，已回滚并留证）；P1 全 7-body 静态展开变体 → 编译器跨核 flag 槽耗尽（insert_sync.cc:1993）编译失败；P2 首次 capture `r3_p2_wl2_r0_2p2` 的 PipeUtilization aic_time 计数异常（Task Duration 7.488 µs 有效），已标 invalid 且不用于 pipe 判读。未做项：未改 `row_panel`/`persistent`/`v3`/dispatch；未手写跨核 flag/同步；未做乘法掩码；未改 L0C origin、BL/BM/BN、输出契约、split-K/四带/28 块整面板等已否决方向；未改部署 kernel/op/manifest/test/bench/wrapper；未产出 `perf_feedback.md`；未做 light 路径的静态展开（会触及跨核 flag 槽上限）。 |
| **异常记录** | 无占位符；blocked 分支未写入 `perf_records.jsonl`；有效 capture 的 `OpBasicInfo.csv` 均为单 `main_kernel` 行、Task Duration 有效。 |

## Skill Retrospective

| 现象 | 归因 | 证据 | 建议 |
|---|---|---|---|
| 2p7b 重块 AIC 串行链靠 **静态展开 3 个 band0 任务 + 每任务独立 L1 输入槽 + hoist MTE2 拷贝** 解耦：heavy mte2 2.999→1.948 µs、aic mean 5.832→4.693、Task Duration 跨 3 窗口 −4.1%~−6.4%（8/9 配对同向） | 单 L1 输入集 + 任务循环使下一任务 MTE2 等上一任务 MTE1 读完 L1；在 L1 312–320 KB（<512 KB）容量内为各任务设独立槽并提前发射后，MTE2 可与 MTE1/M/FIX/AIV 并发；`fixpipe` 忙时反升（1.15→1.62）是重叠的直接证据 | `profiles/codegen/base/half_panel_src.py` vs `p1/half_panel_src.py`（1165–1193 行 6 条 nd2nz hoist；L1 320 KB）；`r2_p1`/`r3_p2` PipeUtilization heavy 行；`perf_records.jsonl` | P 类模式候选：小 shape 多任务持久/循环 kernel 若 `mte2 ≈ 0.4–0.55×wall` 且单 L1 输入集，可按块类别静态展开任务并做每任务 L1 staging + hoist MTE2；先看 L1 容量与 flag 槽上限 |
| P0 `cvh/coh` 仅 UB 双缓冲在当前编译器上生成死锁（L0-5 507015），仅 `cvh` 可用、仅 `coh` 死锁 | `coh` 双缓冲触发 InsertSync 跨任务 MTE3↔V 事件方案（init 4 notify、跨任务 wait/notify 0/1/2/3，band0 内 event 3 嵌套在 z 循环），与 base 的 4 路 intra 协议组合形成等待闭环；perf11 P0 因同时双缓冲 `x1/y1` 把 intra 压成 2 路而侥幸通过 | `profiles/codegen/p0/half_panel_src.py` vs base（intra/MTE3-V sync diff）；`logs/r1/p0_precision_all.log`；`/root/ascend/log/debug/plog/` timeout or trap error | R 类规则候选：runtime `if/else` band 分支路径上，UB→GM 输出缓冲双缓冲可能触发跨任务 MTE3↔V 事件与 intra 协议组合死锁；移植前先 compile-only 核对生成码同步图并做小 probe，不要只看 `--level all` 的通过记录（perf11 组合形态不同） |
| P1/P2 生成码的 intra-core flag 高水位超限被 `RewriteFlagToBuf` 溢出为 54 对 `asc_lock/asc_unlock`，但精度全过；进一步 7-body 展开编译失败于跨核 flag 槽分配 | 静态展开增加并发依赖块，编译器 flag 分配器（dav-3510 每方向 8 个 id、跨核槽有限）需要 spill；跨核槽耗尽直接 InternalError | `logs/phase0/compile_dump_p1.log` 警告列表；`p1/half_panel_src.py` asc_lock=54；`logs/phase0/compile_dump_p1.log` 首次失败 `insert_sync.cc:1993 cross_core_base=-1` | R 类规则：把任务体整块静态复制会同时消耗 intra-core 与 cross-core flag 槽；优先进化到“单循环 + 独立缓冲槽”或按瓶颈块最小展开，并检查生成码 `asc_lock` 数量与编译器告警 |
| P2（`zh=16`）相对 P1 同窗口中位仅 −1.9%~−2.9%、配对 3/6，但相对 baseline 跨 3 窗口 8/9 配对同向；`zh` 改变使 vec 上升（fill 2×）与 mte3 略降互相抵消 | 零写回指令延迟/发射开销与 SIMT fill 字节的权衡；`zh=16` 在 P1 后 AIV 主导阶段略优，但 2p7b 小 shape ±2–5% 窗口噪声覆盖小差异 | `perf_records.jsonl` r3_p2/r3_p2_b/r_final 行；`r3_p2` r1/r2 PipeUtilization；`profiles/codegen/p1/p2/half_panel_src.py`（z 循环 trip 4/8→2/4、ub2gm 19 不变） | D/P 类候选：零写回粒度 `zh` 8→16 对 flat MTE3 收益 <3%；在 AIV 主导的小 shape 上需多窗口/多臂裁决，避免单窗口误判 |
| `r3_p2_wl2_r0_2p2` 的 PipeUtilization `aic_time` 出现 1826–3385 µs，同目录 OpBasicInfo Task Duration 7.488 µs 与后续轮 r1/r2 正常 | 单次 msopprof 采集的 pipe 计数器异常（疑似首个 capture 的 profiling counter 未稳定），非 kernel 实际时延；Task Duration 口径仍有效 | `profiles/r3_p2/r3_p2_wl2_r0_2p2/**/OpBasicInfo.csv` 与 `PipeUtilization.csv`；r1/r2 同臂 aic_time 4.62–5.80 µs | R 类规则：同一次 capture 的 OpBasicInfo 有效不等于 PipeUtilization 有效；发现量级异常（>100 µs）应将该 capture 的 pipe 数据判 invalid 并换轮次取 pipe，Task Duration 记录可保留 |

### 价值点提案（vp_type + 证据三件套）

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **P：half-panel 重块 3×band0 静态展开 + 每任务独立 L1 staging + MTE2 hoist（单变量）把 heavy aic mean 5.832→4.693、mte2 2.999→1.948 µs，2p7b 跨 3 窗口 −4.06%~−6.40%（8/9 配对同向）** | P | `profiles/codegen/base/half_panel_src.py` vs `p1/half_panel_src.py`（6 nd2nz hoist、L1 320 KB）；`profiles/r2_p1/`、`r3_p2/` PipeUtilization；`perf_records.jsonl` r2_p1/r3_p2/r3_p2_b/r_final 行 | `_patch_p1_half_panel_prefetch.py` 对 `baseline_deployed.py` 生成 round2_p1；compile_dump 复现 half sha `41e3a835…`；`tri_runner.py --workload wl2 --rounds 3 --arms base=… p1=…` | TileLang ascend 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 2026-12-17 |
| **D：2p7b 2p7b P2（P1 + zh=16）最终 3 窗口同窗口交错：base 7.489→7.010（−6.40%，3/3）、7.495→7.191（−4.06%，3/3）、7.505→7.177（−4.37%，2/3）；合并 7.495→7.177（−4.24%，8/9 配对同向），MBU 69.9→73.1%，`--level all` 全过** | D | `perf_records.jsonl` 51 行；`profiles/final_table.json`；`profiles/r3_p2/`、`r3_p2_b/`、`r_final/`；`logs/r3/final_precision_all.log` | `_patch_p2_half_panel_zh16.py` 对 round2_p1 生成 round3_p2；`tri_runner.py --workload wl2 --rounds 3 --arms base=… p1=… p2=…`；`tri_runner.py --workload wl{1,2,3} --rounds 3 --arms base=… final=…` | 同上 |
| **R：runtime band 分支 half-panel 上的 `coh`（UB→GM 输出）静态双缓冲触发 InsertSync 跨任务 MTE3↔V 事件 + 4 路 intra 协议死锁（L0 507015 timeout or trap）；仅 `cvh` 可用** | R | `profiles/codegen/p0/half_panel_src.py` vs base；`logs/r1/p0_precision_all.log`；`/root/ascend/log/debug/plog/plog-213980_*.log`（timeout or trap） | `_patch_p0_cvh_double_buffer.py` 对 baseline 生成 round1_p0；设备 probe `SSDChunkCouplingFwdOp_round1_p0.py --level all`；仅 coh 变体复现 | 同上 |
| **R：跨核 flag 槽耗尽错误与 intra-core flag 高水位溢出（54 asc_lock spill）；整块复制任务体不是无代价的** | R | `compile_dump_p1.log` 首次 7-body 展开失败 `insert_sync.cc:1993 cross_core_base=-1`；P1/P2 警告 `FIX_M=10…V_MTE3=16` 与生成码 `asc_lock=54/54`（精度全过） | `compile_dump.py` 分别编译 7-body 变体与 round2_p1/round3_p2 | 同上 |
| **D：single capture 的 PipeUtilization aic_time 异常（1826–3385 µs）而 OpBasicInfo Task Duration 7.488 µs 正常，须将 pipe 数据判 invalid 但保留 Task Duration 记录** | D | `profiles/r3_p2/r3_p2_wl2_r0_2p2/**/PipeUtilization.csv` vs `OpBasicInfo.csv`；同臂 r1/r2 正常 | 重跑 `tri_runner --label r3_p2 --workload wl2` 并检查两份 CSV | 同上 |
| **C：SSDChunkCoupling 2p7b half-panel 重块 L1 staging + 预取案例（perf12）** | C | 上述 P/D/R 全部证据；`profiles/codegen/{base,p1,p2,final}/`；`final_table.json`；最终件 sha `fbe122d4…` | `examples/ssd_chunk_coupling_perf12/perf_opt/`（patch 脚本、`tri_runner.py`、`bench_one.py`、`make_records_perf12.py`、`compile_dump.py`） | 同上 |

> 写盘边界限定在 `examples/ssd_chunk_coupling_perf12/perf_opt/`，未直接追加到 `.agents/platforms/.../knowledge/*`；`tilelang-skill-evolver` 可原样登记。

## 工件与复现命令

- 最终：`perf_opt/SSDChunkCouplingFwdOp.py`（sha `fbe122d4…`）。
- 分支与补丁：`SSDChunkCouplingFwdOp_round1_p0.py` / `_patch_p0_cvh_double_buffer.py`；`SSDChunkCouplingFwdOp_round2_p1.py` / `_patch_p1_half_panel_prefetch.py`；`SSDChunkCouplingFwdOp_round3_p2.py` / `_patch_p2_half_panel_zh16.py`。
- 工具：`compile_dump.py`（compile-only 生成码/哈希）、`identity_check.py`（AST 函数体对齐）、`tri_runner.py` / `bench_one.py`（同口径采集）、`summarize_profile.py`、`make_records_perf12.py`（从 OpBasicInfo.csv 生成 records / final_table）。
- 记录与数据：`perf_records.jsonl`（51 行）、`workload_inventory.json`、`profiles/final_table.json`、`profiles/codegen/{base,p0,p1,p2,final}/`、`profiles/base_wl{1,2,3}/`、`r2_p1/`、`r3_p2/`、`r3_p2_b/`、`r_final/`、`r2_p1_wl2.json`、`r3_p2_wl2.json`、`r3_p2_b_wl2.json`、`r_final_wl{1,2,3}.json`。
- 日志：`logs/phase0/compile_dump_{base,p0,p1,p2,final}.log`；`logs/r1/{identity_check,p0_precision_all}.log`；`logs/r2/{identity_check,p1_precision_all,p1_tri_wl2}.log`；`logs/r3/{identity_check,p2_precision_all,p2_tri_wl2,final_identity_check,final_precision_all,final_tri_wl{1,2,3},p2_b_tri_wl2}.log`；`logs/r_final/{make_records,final_tri_wl{1,2,3}}.log`。
- 复现（cwd=`examples/ssd_chunk_coupling_perf12`，先 `source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh` 并导出 `TILEOPS_TASK_DIR=$PWD TMPDIR=/workspace/tmp TMP=/workspace/tmp TEMP=/workspace/tmp TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd12`，采集前清 `/tmp/tileops_msprof_*`）：
  - `/workspace/venv-ascend950/bin/python3 perf_opt/_patch_p0_cvh_double_buffer.py perf_opt/baseline_deployed.py perf_opt/SSDChunkCouplingFwdOp_round1_p0.py`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/_patch_p1_half_panel_prefetch.py perf_opt/baseline_deployed.py perf_opt/SSDChunkCouplingFwdOp_round2_p1.py`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/_patch_p2_half_panel_zh16.py perf_opt/SSDChunkCouplingFwdOp_round2_p1.py perf_opt/SSDChunkCouplingFwdOp_round3_p2.py`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/compile_dump.py perf_opt/SSDChunkCouplingFwdOp.py perf_opt/profiles/codegen/final`
  - `/workspace/venv-ascend950/bin/python3 "$PWD/perf_opt/SSDChunkCouplingFwdOp.py" --level all`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/tri_runner.py --workload wl2 --rounds 3 --label r3_p2 --arms base="$PWD/perf_opt/baseline_deployed.py" p1="$PWD/perf_opt/SSDChunkCouplingFwdOp_round2_p1.py" p2="$PWD/perf_opt/SSDChunkCouplingFwdOp_round3_p2.py"`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/tri_runner.py --workload wl{1,2,3} --rounds 3 --label r_final --arms base="$PWD/perf_opt/baseline_deployed.py" final="$PWD/perf_opt/SSDChunkCouplingFwdOp.py"`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/make_records_perf12.py`

## 生产采纳与 3 次中位（2026-12-17，post-Stage4）

- **采纳对象**：`perf_opt/SSDChunkCouplingFwdOp.py`（perf12 final，sha `fbe122d4e88a43219fa8b0303fcb6cf421d59b6b5f1b360053d067212c71847b`）→ 部署生效件 `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`（sha 相同；`cmp` 通过）。
- **备份**：旧部署件（sha `9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d`）已备份到 `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/history_version/_ssd_chunk_coupling_kernel_pre_perf11_12.py`（sha `9b6aecaf…`，`cmp` 通过）。采纳记录：`logs/prod_adopt/adopt_copy.log`。
- **回归**：
  - `pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q` → **8 passed, 4 deselected**（rc=0，`logs/prod_adopt/pytest_mamba.log`）。
  - 部署件 `--level all` → **L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]`（rc=0，`logs/prod_adopt/deployed_precision_all.log`）。
- **三次单算子生产 msprof 报告**（顺序执行，保持新 run-id 目录、未覆盖旧报告；每次前清 `/tmp/tileops_msprof_*`，`TMPDIR=/workspace/tmp`，`TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling`，`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd12`）：
  - 命令（cwd=`examples/TileOPs`）：`/workspace/venv-ascend950/bin/python3 -m tileops.reporting.cli run --op SSDChunkCouplingFwdOp --prof-mode msprof --pytest-arg=-k --pytest-arg=ssd_chunk_coupling`
  - 三次均 `status=passed`、correctness **8/8 passed**、`invalid=0`、`blocked=0`、`profiler_valid=true` 3/3；`acceptance_summary` 的 MFU 3/3 `failed` 均为 `class=memory` 的正常上限（`memory-bound: MFU is capped at AI/balance = 13.54% by HBM bandwidth`），非性能/精度失败。

| 次序 | run-id | 报告目录（保留交付） |
|---|---|---|
| #1 | `20261217_042211_476962_SSDChunkCouplingFwdOp` | `examples/TileOPs/reports/tileops/20261217_042211_476962_SSDChunkCouplingFwdOp/` |
| #2 | `20261217_042321_148097_SSDChunkCouplingFwdOp` | `examples/TileOPs/reports/tileops/20261217_042321_148097_SSDChunkCouplingFwdOp/` |
| #3 | `20261217_042430_761184_SSDChunkCouplingFwdOp` | `examples/TileOPs/reports/tileops/20261217_042430_761184_SSDChunkCouplingFwdOp/` |

**逐次逐 case 数值（`t_op_us` / MBU（`mu_value`，对名义 1.6 TB/s）/ MFU）**

| 次序 | mamba2-780m | mamba2-2p7b | mamba2-grouped-prefill |
|---|---|---|---|
| #1 | 5.034 / 52.075% / 7.054% | 7.408 / 70.773% / 9.586% | 39.442001 / 119.634% / 16.204% |
| #2 | 5.010 / 52.324% / 7.087% | 7.236 / 72.456% / 9.814% | 39.195 / 120.388% / 16.306% |
| #3 | 5.063 / 51.776% / 7.013% | 7.712 / 67.983% / 9.208% | 39.723 / 118.787% / 16.090% |
| **3 次中位** | **5.034 / 52.075% / 7.054%** | **7.408 / 70.773% / 9.586%** | **39.442001 / 119.634% / 16.204%** |

- 逐次 MBU 汇总：算术平均 MBU #1 **80.83%** / #2 **81.72%** / #3 **79.52%**；加权 MBU（总字节 88,080,384 B / 每次三 case 总时延 51.884 / 51.441 / 52.498 µs，再除名义 1.6 TB/s）#1 **106.10%** / #2 **107.02%** / #3 **104.86%**。
- 3 次中位汇总：算术平均 MBU = (52.075 + 70.773 + 119.634)/3 = **80.83%**；加权 MBU = 88,080,384 B / (5.034 + 7.408 + 39.442001 = 51.884001 µs) / 1.6 TB/s = **106.10%**。
- grouped 三次均带 `bandwidth-above-nominal-hbm(1.6): measured 1:1 mixed peak ~2.0-2.15 TB/s on this part (no L2 step in a 1.57x-L2 capacity sweep); not a defect` 注记（MBU >100% 来自名义 1.6 TB/s 分母口径，非缺陷）；780m/2p7b 无该注记。MFU 的 `AI/balance = 13.54%` 上限注记三次 3/3 均在。

**与旧 3 次中位（部署基线 `9b6aecaf`：5.151 / 7.338 / 44.372 µs，MBU 50.89 / 71.45 / 106.34）对比**

| case | 旧 3 次中位 t_op / MBU / MFU | 新 3 次中位 t_op / MBU / MFU | t_op 变化 | MBU 变化 | MFU 变化 | 新 3 次范围 |
|---|---|---|---:|---:|---:|---|
| mamba2-780m | 5.151 µs / 50.89% / 6.89% | **5.034 µs / 52.075% / 7.054%** | **−2.27%**（−0.117 µs） | +1.18 pp | +0.16 pp | 5.010–5.063 µs |
| mamba2-2p7b | 7.338 µs / 71.45% / 9.68% | **7.408 µs / 70.773% / 9.586%** | **+0.95%**（+0.070 µs，窗口噪声内） | −0.68 pp | −0.09 pp | 7.236–7.712 µs |
| mamba2-grouped-prefill | 44.372 µs / 106.34% / 14.40% | **39.442 µs / 119.634% / 16.204%** | **−11.11%**（−4.930 µs） | +13.29 pp | +1.80 pp | 39.195–39.723 µs |

- **回退判断**：grouped 明显提升（−11.11%，三次范围 39.195–39.723 µs 均低于旧中位 44.372 µs）；780m 提升（−2.27%，row_panel 生成源码与旧件同 sha，属同向噪声）；**2p7b 生产 3 次中位 7.408 µs 比旧 7.338 µs 高 0.95%（#2 7.236 落在预期 7.0–7.2 区间，#3 7.712 为单次高波动样本）**，在既有 ±5% 生产窗口噪声内，且 perf12 `r_final`/`r3_p2`/`r3_p2_b` 同窗口交错 A/B（部署字节完全相同）为 8/9 配对更快、合并中位 −4.24%；因此判定**非代码回退**，但严格按“生产 3 次中位”口径 2p7b 本次未验证出提升，已在遗留项如实记录。三次旧/新范围分别为旧 7.277–7.524、新 7.236–7.712。
- **perf_records 回写**：`append_production_perf12.py` 向 `perf_opt/perf_records.jsonl` **append-only** 追加 **9 行** `phase=merged`（3 次报告 × 3 tune case；总行数 51→60，原 51 行未改；`artifact_sha256=fbe122d4…`，含 `adoption_run` / `duration_us` / `mbu_percent` / `mfu_percent` / `acceptance_notes` / `msprof_raw_path` / `report_status=passed`）。`statectl gate 4 --dir examples/ssd_chunk_coupling_perf12` 复核仍 `pass=true`。
- **遗留 / 分母口径**：无 GPU 同 shape 对照（既有排除项，需 GPU 机器）；MBU 分母仍为名义 1.6 TB/s（grouped >100% 报告自带实测混合读写峰值 ~2.0–2.15 TB/s 注记）；MFU 因 HBM 带宽上限固定 13.54% cap（memory-bound，非缺陷）；2p7b 生产 3 次中位未显示比旧件提升（+0.95% 噪声），若需严格生产口径收益证明建议追加同窗口生产样本或接受交错 A/B 证据。
- **未改**：op / manifest / test / bench / wrapper / 团队仓均未改；仅覆盖部署 kernel 并新增其 `history_version` 备份。
- Raw logs：`logs/prod_adopt/adopt_copy.log`、`pytest_mamba.log`、`deployed_precision_all.log`、`report_run_1.log`、`report_run_2.log`、`report_run_3.log`。

### 补跑 3 次生产报告（#4–#6）与 6 次中位复核（2026-12-17）

为确认生产口径（首次 3 次中 2p7b #3=7.712 µs 为高波动样本），在当前部署件 `fbe122d4…` 上顺序补跑 3 次相同单算子生产 msprof 报告（每次前清 `/tmp/tileops_msprof_*`，`TMPDIR=/workspace/tmp`，环境与命令同前；新 run-id 目录保留，未改 kernel/op/manifest/test/bench/wrapper）：

- #4 run-id `20261217_042638_837110_SSDChunkCouplingFwdOp`（`logs/prod_adopt/report_run_4.log`）
- #5 run-id `20261217_042751_925983_SSDChunkCouplingFwdOp`（`logs/prod_adopt/report_run_5.log`）
- #6 run-id `20261217_042859_582125_SSDChunkCouplingFwdOp`（`logs/prod_adopt/report_run_6.log`）

三次均 `status=passed`、correctness **8/8**、`invalid=0`、`blocked=0`、`profiler_valid=true`；MFU 仍为 `class=memory` 的 `AI/balance = 13.54%` 上限（非缺陷）。

**全部 6 次逐 case 数值（`t_op_us` / MBU / MFU）**

| 次序 | run-id | mamba2-780m | mamba2-2p7b | mamba2-grouped-prefill |
|---|---|---|---|---|
| #1 | `20261217_042211_476962_SSDChunkCouplingFwdOp` | 5.034 / 52.075% / 7.054% | 7.408 / 70.773% / 9.586% | 39.442 / 119.634% / 16.204% |
| #2 | `20261217_042321_148097_SSDChunkCouplingFwdOp` | 5.010 / 52.324% / 7.087% | 7.236 / 72.456% / 9.814% | 39.195 / 120.388% / 16.306% |
| #3 | `20261217_042430_761184_SSDChunkCouplingFwdOp` | 5.063 / 51.776% / 7.013% | 7.712 / 67.983% / 9.208% | 39.723 / 118.787% / 16.090% |
| #4 | `20261217_042638_837110_SSDChunkCouplingFwdOp` | 5.556 / 47.182% / 6.391% | 7.299 / 71.830% / 9.729% | 38.037 / 124.053% / 16.803% |
| #5 | `20261217_042751_925983_SSDChunkCouplingFwdOp` | 5.128 / 51.120% / 6.924% | 7.756 / 67.598% / 9.156% | 37.638 / 125.368% / 16.981% |
| #6 | `20261217_042859_582125_SSDChunkCouplingFwdOp` | 4.999 / 52.439% / 7.103% | 7.140 / 73.430% / 9.946% | 37.532 / 125.722% / 17.029% |
| **6 次中位** | — | **5.0485 / 51.926% / 7.034%** | **7.3535 / 71.302% / 9.658%** | **38.616 / 122.221% / 16.555%** |

- 6 次中位逐 case 范围：780m 4.999–5.556 µs；2p7b 7.140–7.756 µs；grouped 37.532–39.723 µs。
- 逐次算术平均 MBU：#1 80.83% / #2 81.72% / #3 79.52% / #4 81.02% / #5 81.36% / #6 83.86%；逐次加权 MBU：#1 106.10% / #2 107.02% / #3 104.86% / #4 108.17% / #5 108.96% / #6 110.83%。
- 6 次中位汇总：算术平均 MBU = (51.926 + 71.302 + 122.221)/3 = **81.82%**；加权 MBU = 88,080,384 B / (5.0485 + 7.3535 + 38.616 = 51.018 µs) / 1.6 TB/s = **107.90%**。

**6 次中位 vs 旧 3 次中位（`9b6aecaf`：5.151 / 7.338 / 44.372 µs）**

| case | 旧 3 次中位 t_op / MBU / MFU | 新 6 次中位 t_op / MBU / MFU | t_op 变化 | MBU 变化 |
|---|---|---|---:|---:|
| mamba2-780m | 5.151 µs / 50.89% / 6.89% | **5.0485 µs / 51.926% / 7.034%** | **−1.99%** | +1.04 pp |
| mamba2-2p7b | 7.338 µs / 71.45% / 9.68% | **7.3535 µs / 71.302% / 9.658%** | **+0.21%**（+0.016 µs，噪声平区） | −0.15 pp |
| mamba2-grouped-prefill | 44.372 µs / 106.34% / 14.40% | **38.616 µs / 122.221% / 16.555%** | **−12.97%** | +15.88 pp |

- **2p7b 判定**：6 次中位 7.3535 µs **未低于**旧 3 次中位 7.338 µs（高 +0.016 µs / +0.21%，属测量噪声平区）；6 次中 #2/#4/#6（7.236/7.299/7.140 µs）低于 7.338，另 3 次（7.408/7.712/7.756 µs）偏高，生产单发样本呈高方差/双峰窗口；同窗口交错 A/B（相同字节）仍为 −4.24%（8/9 配对同向）。结论：**生产口径 2p7b 与旧件打平（+0.21%，无统计显著差异），不能声称生产 6 次中位提升，但亦无回退**；780m −1.99%、grouped −12.97% 均提升。
- **perf_records 回写**：`append_production_perf12_b.py` 追加 **9 行** `phase=merged`（#4–#6 × 3 case；总行数 60→**69**，原 60 行未改；`artifact_sha256=fbe122d4…`，含 `adoption_run` / `duration_us` / `mbu_percent` / `mfu_percent` / `acceptance_notes` / `msprof_raw_path` / `report_status=passed`）。`statectl gate 4 --dir examples/ssd_chunk_coupling_perf12` 复核仍 `pass=true`。
- 遗留：无 GPU 对照；MBU 分母名义 1.6 TB/s（grouped 6/6 带 ~2.0–2.15 TB/s 混合峰值注记）；2p7b 生产单发方差大（7.140–7.756 µs），6 次中位与旧件打平（+0.21%），若需生产单发口径的显著收益需更多样本/更严格窗口控制；同窗口交错 A/B 已给 −4.24%。
- 新增 raw logs：`logs/prod_adopt/report_run_4.log`、`report_run_5.log`、`report_run_6.log`。
