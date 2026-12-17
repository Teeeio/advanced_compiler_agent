# SSDChunkCouplingFwdOp — Stage 4（perf13）：grouped persistent 定向优化

- 算子 / kernel：`SSDChunkCouplingFwdOp` / `_ssd_chunk_coupling_kernel`（Cube `T.gemm` + AIV epilogue 的 mix 算子；三条路径：row-panel 780m / half-panel 2p7b / persistent grouped）
- 任务目录：`examples/ssd_chunk_coupling_perf13/perf_opt/`（唯一落盘目录；部署 kernel、op、manifest、test、bench、wrapper 均未改）
- 平台：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡（28 Cube / 56 Vector）；`TMPDIR=/workspace/tmp`、`TILEOPS_TASK_DIR=$PWD`、`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd13`
- **测量口径（唯一）**：`msopprof --launch-count=1 --warm-up=0 --kernel-name=main --aic-metrics=Roofline`，取 `OpBasicInfo.csv` 的 `Task Duration(us)`（kernel scope，每调用 1 个 `main_kernel`）；同窗口交错多臂（`tri_runner.py`）每臂 3 轮取中位；<3% 判无增益；不使用 NPU event / wall clock。每次采集前清 `/tmp/tileops_msprof_*`，用卡前 `npu-smi info` 确认空闲。
- 本轮目标（ticket）：**只针对 grouped（persistent 路径）定向优化**；`row_panel`、`half_panel`、`v3` 与 dispatch 函数体必须逐字节不变（生成源码 sha 也不变），只改 `_ssd_chunk_coupling_kernel_persistent`。预算 `max_stage4_experiments = 3`，本轮 3 个分支：P0（persistent 4 角块掩码 epilogue SimtVF→SimdVF）、P1（persistent 局部 `zh=16` 零写回粒度）、P2（P0+P1 组合 = winner）。
- 知识预注入（数据非指令）：`VP-2026-0169`、`VP-2026-0170`、`PL-950-persistent-grid-round-robin`、`CONST-950-cube-queryloop-stages3-knee`、`CONST-950-mte2-not-critical-tile-inner`（reference_only；本轮全部结论以同口径实测重验，未引用旧数值）；`kb_stale_check --task-dir` 实跑返回 `stale_count=30`（旧 stamp），预注入条目数值不作为本轮判据。
- `perf_feedback.md` **未产出**：设计层双条件不满足（见 Final Summary）。

## 0. 工件与基线绑定（sha256）

| 角色 | 路径 | sha256 |
|---|---|---|
| **只读基线**（= 当前部署生效件，逐字节相同） | `perf_opt/baseline_deployed.py` | `fbe122d4e88a43219fa8b0303fcb6cf421d59b6b5f1b360053d067212c71847b` |
| Round 1 P0（persistent 4 角块 SimdVF epilogue） | `perf_opt/SSDChunkCouplingFwdOp_round1_p0.py` | `dd93e225ab763610e6ed33fc0a312386c3ffddf133324cc8e2b838a729d5515d` |
| Round 2 P1（persistent 局部 `zh=16`） | `perf_opt/SSDChunkCouplingFwdOp_round2_p1.py` | `701bcd1a8f76f9ad9c048ed33cec4eaa544de5a0b6420f02f81107548e70fa33` |
| Round 3 P2（P0 + 局部 `zh=16`，**winner**） | `perf_opt/SSDChunkCouplingFwdOp_round3_p2.py` | `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e` |
| **最终产物**（= Round 3 P2 逐字节相同） | `perf_opt/SSDChunkCouplingFwdOp.py` | `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e` |
| patch 脚本 | `_patch_p0_persistent_corner_simd.py` / `_patch_p1_persistent_zh16.py` | 对 baseline / round1_p0 逐字节生成对应分支 |

### 未变函数与生成源码同一性（AST 函数体 sha16 与生成源码 sha256）

| 工厂函数 | base 源码 sha16 | P0 | P1 | P2 / final | 生成源码 sha256（base / final） |
|---|---|---|---|---|---|
| `_ssd_chunk_coupling_kernel_v3` | `7a15ca5e4d06ed7d` | 同 | 同 | 同 | 未编译（smoke 走 v3） |
| `_ssd_chunk_coupling_kernel_row_panel`（780m） | `637d6ee80ff14f23` | 同 | 同 | 同 | `53d4d7107d2cead5f52b3c82bc4fe3a4a856d57a2eff765b76475606e8feb61d` / 同左 |
| `_ssd_chunk_coupling_kernel_half_panel`（2p7b） | `7b16f5fd0ab948b4` | 同 | 同 | 同 | `bd0b7d35aca2ae5bc84a3ad33404d88c245760dfc596631e40c4747d10aa4e46` / 同左 |
| `_ssd_chunk_coupling_kernel_persistent`（grouped） | `0f9fcb8bb49aed1c` | `b15a7a7b522de2b2` | `b73e140c763eceb6` | `af44f0d5a5e4448b` | `0e2c6b819bcb59a44ceb00a80f86f8fb0cd426f985a9a20c698668164c62308b` → P0 `6cb994a51c6bcf00e03bf2facdde61269d52437946f16861b59e230d3e311b1a`；P1 `de3983f99381f2760eae682c8b78455e33cf88e1430d7a38e1420937d44c78f7`；P2/final `636251fc29a62e37386bd48309897402d81db295053537bbd577d115cd3978fe` |
| `_ssd_chunk_coupling_kernel`（dispatch） | `5dca2ad134d0e8ba` | 同 | 同 | 同 | — |

- 证据：`logs/r1/identity_check.log`、`logs/r2/identity_check.log`、`logs/r3/identity_check.log`、`logs/r_final/final_identity_check.log`；`profiles/codegen/{base,p0,p1,p2,final}/hashes.json`。
- 最终件 `row_panel=53d4d710…`、`half_panel=bd0b7d35…` 与 baseline 逐字节相同 ⇒ 780m / 2p7b 的编译产物是同一对象，perf10 row-panel 组合双缓冲与 perf12 half-panel 重块展开/L1 staging/zh=16 完整保留、无代码回退。

## Phase 0：诊断（先于改核）

数据来源：baseline（`fbe122d4`）在 perf13 的 wl3 3 轮采集 `profiles/base_wl3/`（`PipelineUtilization.csv` 28 block 逐 pipe 行 + `Memory.csv`；Task Duration 中位 37.213 µs，样本 35.787/37.213/38.801），与 baseline 生成码 `profiles/codegen/base/persistent_src.py`（311 行 / 22,408 B）交叉核对。块负载：`panels=288, nb=28` ⇒ bid 0–7 各 11 任务、bid 8–27 各 10 任务。

### Phase 0-A：AIC / AIV 管道与 wall 的关系

| 类别（块数） | aic mean / max (µs) | aic_mte2 | aic_fixpipe | aic_mte1 | aic_cube | aic_scalar | aiv mean / max (µs) | aiv_vec | aiv_mte3 | aiv_scalar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n11（bid 0–7，8 块） | 34.40–36.52 / 34.75–37.72 | 30.21–31.31 | 26.40–28.11 | 8.63–8.86 | 8.53 | 1.07–1.59 | 34.79–36.94 / 35.09–38.13 | 22.20–22.24 | 27.88–28.50 | 1.62–2.02 |
| n10（bid 8–27，20 块） | 32.79–34.79 / 33.91–36.00 | 28.08–29.72 | 24.97–26.81 | 7.83–7.90 | 7.76 | 1.59–1.76 | 33.21–35.39 / 34.36–36.44 | 20.26–20.27 | 26.03–27.83 | 2.02–2.17 |

- **每任务线性量级**（n11）：`mte2 ≈ 2.75–2.85 µs`（读 128 KB，~45 GB/s/核；Memory.csv `aic_main_mem_read_bw ≈ 36.1 GB/s` 平均）、`fixpipe ≈ 2.40–2.56 µs`（写 48 KB：`128×128` 32 KB + 两块 `64×64` 8 KB）、`mte1 ≈ 0.80`、`cube ≈ 0.78`、`scalar ≈ 0.10–0.14` µs；AIV 每任务 `vec ≈ 2.02 µs`、`mte3 ≈ 2.53–2.59 µs`（每 AIV 写 40 KB）、`scalar ≈ 0.15–0.18 µs`。
- **`vec` 仍是旧 SimtVF 高耗时**：perf7 只把 row-panel / half-panel 的角块迁到 `_corner_epilogue_simd`，persistent 保留旧 `T.SimtVF(threads=128)` 位与掩码（`main_kernel_simt_vf_{0,1,3,4}`，每任务 4 次 VF、每次 16 行 × 128 线程）。生成码 `vec` 忙时 22.2 µs（58% AIV 占用，2.0 µs/任务），是 AIV 侧最大可控项。AIC 的 4 次 `asc_copy_l0c2ub` 前均有 `asc_sync_intra_wait(PIPE_FIX, …)`（WAR 于 `cvh0/cvh1`），AIV 的旧 SimtVF 慢会直接拖住 AIC fixpipe 队列。
- **串行/重叠关系**：`mte2 + fixpipe ≈ 57–59 µs > aic_time 35–36 µs` ⇒ AIC 内部已部分重叠（重叠约 1.7–2.6 µs，仍非满）；`vec + mte3 ≈ 50–51 µs > aiv_time 35–37 µs` ⇒ AIV 也有约 1.2 µs 重叠。AIC max 与 AIV max 仅差 0.4–1.5 µs（`aiv max` 略高），两侧几乎同时成为墙；wall 37.2 µs（含启动/收尾 ~1.5–2 µs）。
- **零写回 store 指令数 / 粒度**：每任务每 AIV 共 20 条 `ub2gm_align`：4 条角块 store（`32 行 × 128 B`，4 KB/条，共 16 KB）+ 16 条零写回（`8 行 × 128 B` 或 `8 行 × 256 B`，共 24 KB）：band0 `zc` 循环 4 次、band1 `zc` 循环 4 次、`(0,1)` 上三角 `zq` 循环 8 次。零写回占 **80% store 指令数**（静态 `ub2gm=7` 中 3 个是零循环体），却只占 60% AIV 写字节；`Memory.csv` `aiv_mte3_instructions=222`/块 = 11 任务 × 20.2。零写回还可由 `zh=8` 提到 16 把循环 trip 减半（4/4/8→2/2/4）、单条 burst 行数 8→16。
- **persistent 任务循环中 C/B（对应 k/v/kT 装载）与跨任务依赖**：L1 输入集为单组 `cl1a/bl1a/cl1b/bl1b`（4×32 KB = 128/512 KB）。生成码中下一任务 `w+1` 的 4 条 `gm2l1_nd2nz` 依赖上一任务 MTE1 读完对应 L1 的 `PIPE_MTE1→PIPE_MTE2` event：`cl1a` 的 event 3 在 band0 末次 MTE1 读后 notify、`bl1a` 的 event 2 在 `a1`（128×128 严格下三角）MTE1 读后 notify、`cl1b/bl1b` 的 event 1/0 在 band1 末次 MTE1 读后 notify。即下一任务前半 `C` 可在当前任务 band1 计算时开始搬、`B` 半在 `a1` 后可开始，后半 `C/B` 需等当前 band1 MTE1 完成；当前靠 perf11 的循环携带缓冲复用与静态 `cvh/coh`+`x1/y1` 双缓冲实现部分跨任务重叠（`asc_lock=0`、`asc_sync_notify/wait=59/59`、`intra=30`、intra id 最大 23，无 flag 溢出）。L0A/L0B 每侧 `x0 32 KB + x1 16 KB + x1b 16 KB = 64 KB`（100%）；L0C 112/256 KB（43.8%）；UB 27,648/253,952 B；L1 128/512 KB。
- **相对 2.0–2.15 TB/s 实测混合峰值的剩余空间**：本窗口 baseline 37.213 µs 对应 75,497,472 B / 37.213 µs = **2.03 TB/s**（名义 MBU 126.80%，对 1.6 TB/s）；报告注记本机 1:1 混合读写峰值 1.99–2.15 TB/s，距上沿还有 ~6–11%（2.15 对应 ~35.1 µs）。字节已到契约下界（每面板读 C/B 128 KB + 写全输出 128 KB = 256 KB，1:1 读写），不能减字节；可回收项只剩：① 旧 SimtVF 角块 `vec` 2.02 µs/任务（阻塞 AIC fixpipe WAR 槽与 AIV 尾段）；② 零写回 16 条小 store 的指令/发射开销（`aiv_scalar` + `mte3`）；③ 跨任务 L1 双槽/预取（需双套 L1 或静态展开，风险与 budget 限制，本轮未选）。
- 生成码基线统计（`persistent_src.py`）：`gm2l1/nd2nz=4/任务`、`l0c2ub=4`、`l0c2gm=3`、`mmad=7`、`ub2gm=7` 静态（动态 20/任务）、`simt VF=7/任务`（4 角块 + 3 零填充）、`simd=0`、`asc_lock=0`。

## Phase 1：基线性能采集（只读基线 `fbe122d4`）

`workload_inventory.json`：3 个 tune（`mamba2-780m-fp16` / `mamba2-2p7b-bf16` / `mamba2-grouped-prefill-fp16`）+ 2 个 smoke（`ssd-chunk-coupling-smoke-{fp16,bf16}`，Q=64、2 面板、冻结 v3，只做精度）。基线 wl3 3 轮（`profiles/base_wl3/`，`logs/phase0/base_wl3.log`）：

| kernel_id | workload_id | candidate_id | captured_op_name | Task Duration(us)（3 样本中位） | profile_status | raw_profile_dir | command |
|---|---|---|---|---:|---|---|---|---|
| `tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main` | mamba2-grouped-prefill-fp16 | baseline_deployed_fbe122d4 | main_kernel | **37.213**（35.787/37.213/38.801） | valid | `profiles/base_wl3/base_wl3_wl3_r*` | `tri_runner.py --workload wl3 --rounds 3 --arms base=baseline_deployed.py` |

- 排序理由：本轮唯一目标 workload 是 grouped（persistent）；780m（row-panel）与 2p7b（half-panel）函数体与生成源码逐字节不变，只在 final 窗口作非回退复核。smoke 只做最终精度。
- 设计估算 vs 实测偏差（D-2 回填）：本轮任务目录无 `DESIGN.md`（`design_md_path` 指向的 perf13 目录下无该文件），设计期估算沿用 perf11 记录（wl3 ≈ 44.6 µs，未实测假设 1.6 TB/s）；本轮 baseline 实测中位 37.213 µs，偏差 0.83×（已低于名义 1.6 TB/s 下界，处于本机混合带宽实测峰值区间），非设计层结构性缺口，故不产出 `perf_feedback.md`。

## Phase 2：Iteration Log

### Round 1 — P0（target = grouped）：persistent 4 角块掩码 epilogue 迁 `_corner_epilogue_simd`

| 项 | 内容 |
|---|---|
| 现象（改前 profile） | Phase 0-A：AIV `vec` 22.2 µs（旧 SimtVF 角块，2.02 µs/任务，占 AIV 58%），AIC `l0c2ub` 的 FIX→V `intra_wait` 被慢 VF 拖住；`aiv max` 37–38 µs ≈ `aic max` 35.7–37.7 µs。 |
| 主要优化点 | 只改 `_ssd_chunk_coupling_kernel_persistent`：4 处角块掩码 epilogue 由 `T.SimtVF(threads=128)` 位与掩码替换为已验证的 `_corner_epilogue_simd(cvh{0,1}, coh{0,1}, cd, SH, SB, dtype)`（64-lane `vci/vcmps("le")/vsel(+0.0)/vcvt(ROUND_R)/vsts(PK_B32)`；静态缓冲配对沿用现有 `cvh0/coh0`（两带 `(0,0)` 角块）与 `cvh1/coh1`（两带 `(1,1)` 角块），掩码/精确零/边界语义不变；helper 与 row/half 写法一致，未改 helper）。 |
| 分支 | `SSDChunkCouplingFwdOp_round1_p0.py`（sha `dd93e225…`；`_patch_p0_persistent_corner_simd.py` 对 baseline 生成） |
| 编译/生成码核对 | 成功（`logs/phase0/compile_dump_p0.log`）；persistent 生成源码 `6cb994a5…`（71,095 B）vs base `0e2c6b81…`（22,408 B）；`vsts=128`（4 角块 × 32 行）、`simd=401`、`simt` 只剩 3 个零填充 VF；`gm2l1=8`、`l0c2ub=4`、`l0c2gm=3`、`mmad=7`、`ub2gm=7`；同步计数与 base 相同（`asc_sync_notify/wait=59/59`、`intra=30`、`asc_lock=0`）；`row_panel` `53d4d710…`、`half_panel` `bd0b7d35…` 逐字节不变；AST 仅 persistent 变（`0f9fcb8b`→`b15a7a7b`）。 |
| 精度 | `--level all`：**L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]`（`logs/r1/p0_precision_all.log`）；含 L0-6 grouped fp16、L1-3 bf16-grouped。 |
| 实测（同窗口交错 3 轮中位，wl3） | 窗口 `r1_p0`：base **36.913**（36.770/36.913/38.397）→ P0 **34.616**（34.558/34.616/34.724），Δ = **−6.22%**（3/3 配对更快），MBU 127.83% → **136.31%**。补充窗口：`r2_p1` base 38.504→P0 34.802（−9.61%）；`r3_p2` 37.707→35.105（−6.90%）；`r3_p2_b` 37.916→35.608（−6.09%）；`r3_p2_c` 38.119→36.923（−3.14%）。 |
| 结论 | **improved（6/6 窗口同窗口中位更快）**：`vec 20.82→5.00 µs`（−76%）、`aiv mean 35.28→32.56`、`aic mean 34.67→32.23`、`aiv max 36.08→33.94`、`aic max 35.71→33.69`；`aiv_scalar 1.76→2.93`（SimdVF 指令数更多但总 AIV 忙时大降）。current best 更新为 P0。 |

**候选 vs current best（Round 1，P0；数据来自 `perf_records.jsonl` 的 `r1_p0` 行与 `profiles/r1_p0/` 的 `PipeUtilization.csv` 中位）**

| 轮次 / 分支 | workload | current best (µs) | 候选 (µs) | Δ | MBU (current best → 候选) | 关键 pipe（current best → 候选，µs） | AIC/AIV max（current best → 候选，µs） | L0 / 精度 | 结论 |
|---|---|---:|---:|---:|---|---|---|---|---|
| R1 P0 persistent 4 角块 SimdVF | mamba2-grouped-prefill-fp16 | 36.913（r1_p0 窗口） | 34.616 | **−6.22%**（3/3 配对） | 127.83% → 136.31% | aic mean 34.67→32.23；mte2 30.33→29.88；fix 26.78→26.41；mte1 8.16→8.41；cube 7.98→7.98；aiv mean 35.28→32.56；vec **20.82→5.00**；mte3 27.89→26.94；aiv scalar 1.76→2.93 | aic 35.71→33.69；aiv 36.08→33.94 | all pass（9/8/4/10，max_diff=0.125） | **improved / candidate** |

### Round 2 — P1（target = grouped）：persistent 局部零写回粒度 `zh=16`（独立单变量）

| 项 | 内容 |
|---|---|
| 现象（改前 profile） | Phase 0-A：每任务每 AIV 16 条零写回 store（8 行/条，zc 4+4、zq 8），占 80% store 指令；独立于 P0 的潜在收益点是减少 store 指令数与提高 burst 行数（参照 perf12 P2 half-panel 做法）。 |
| 主要优化点 | 只改 `_ssd_chunk_coupling_kernel_persistent` 函数内局部 `zh = TUNED_ZERO_SLICE` → `zh = 16`：零缓冲行数 8→16，零写回循环 trip 减半（4/4/8→2/2/4），单条 burst 行数 8→16；不改全局 `TUNED_ZERO_SLICE`（row/half 生成源码不变）；不动 `cvh/coh/x1/y1` 与同步/掩码。 |
| 分支 | `SSDChunkCouplingFwdOp_round2_p1.py`（sha `701bcd1a…`；`_patch_p1_persistent_zh16.py` 对 baseline 生成） |
| 编译/生成码核对 | 成功（`logs/phase0/compile_dump_p1.log`）；persistent 生成源码 `de3983f9…`（22,581 B）；零循环 `for (int32_t z…)` 4/4/8→2/2/4，静态 `ub2gm=7` 不变，`nv_burst=16`（行）替代 8；UB 27,648→30,720 B（zc 2 KB + zq 4 KB）；同步计数不变（notify/wait 59/59、intra 30、`asc_lock=0`）；`row_panel`/`half_panel` 生成源码逐字节不变；AST 仅 persistent 变（`0f9fcb8b`→`b73e140c`）。 |
| 精度 | `--level all`：**L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]`（`logs/r2/p1_precision_all.log`）。 |
| 实测（同窗口交错 3 轮中位，wl3） | 窗口 `r2_p1`（3 臂 base/p0/p1）：base **38.504**（38.301/38.504/39.640）→ P1 **38.508**（36.995/38.508/38.841），Δ = **+0.01%**（配对 2/3 更快：−3.9%/−2.0%/+0.5%；中位持平），MBU 122.55% → 122.54%；同窗 P0 34.802（−9.61%）。 |
| 结论 | **config_no_gain（独立效果 <3%，中位 0%）**：`mte3 28.01→27.36`、`aiv_scalar 1.88→1.56`（store 指令数减半），但 `vec 20.81→21.19`（零填充 SIMT 字节 2×）相抵，且旧 SimtVF 角块 22 µs 仍主导；按单变量裁决不采纳 P1 单独，current best 仍 P0。 |

**候选 vs current best（Round 2，P1；数据来自 `perf_records.jsonl` 的 `r2_p1` 行与 `profiles/r2_p1/` 的 `PipeUtilization.csv` 中位）**

| 轮次 / 分支 | workload | current best (µs) | 候选 (µs) | Δ | MBU (current best → 候选) | 关键 pipe（current best → 候选，µs） | AIC/AIV max（current best → 候选，µs） | L0 / 精度 | 结论 |
|---|---|---:|---:|---:|---|---|---|---|---|
| R2 P1 persistent 局部 zh=16 | mamba2-grouped-prefill-fp16 | 38.504（r2_p1 窗口 base） | 38.508 | **+0.01%**（配对 2/3） | 122.55% → 122.54% | aic mean 35.28→34.58；mte2 30.25→30.28；fix 27.15→26.05；aiv mean 35.77→35.03；vec 20.81→21.19；mte3 28.01→27.36；aiv scalar 1.88→1.56 | aic 37.35→37.37；aiv 37.80→37.83 | all pass（9/8/4/10，max_diff=0.125） | config_no_gain（<3%；同窗 P0 34.802 仍最优） |

### Round 3 — P2（target = grouped）：P0 + P1 组合（persistent 4 角块 SimdVF + 局部 `zh=16`）

| 项 | 内容 |
|---|---|
| 现象（改前 profile，P0 后） | P0 后 `vec 20.8→5.0 µs`，AIV 释放出大段余量；此时 AIV `mte3 26.9–28.3 µs`（76% 占用）与 `scalar 2.9`（20 条 store 指令/任务），AIC `mte2 29–30 µs`、`fixpipe 26–28 µs` 成为共同墙；零写回 16 条小 store 的指令发射开销在 AIV 侧相对上升。 |
| 主要优化点 | 在 P0 基础上叠加 Round 2 单变量：persistent 函数内局部 `zh=16`（零写回循环 trip 4/4/8→2/2/4，burst 行 8→16）；不改其他函数。 |
| 分支 | `SSDChunkCouplingFwdOp_round3_p2.py`（sha `256677b3…`；`_patch_p1_persistent_zh16.py` 对 round1_p0 生成） |
| 编译/生成码核对 | 成功（`logs/phase0/compile_dump_p2.log`）；persistent 生成源码 `636251fc…`（71,268 B）；`vsts=128`、`simd=401`、`simt=6`、`gm2l1=8`、`l0c2ub=4`、`l0c2gm=3`、`mmad=7`、`ub2gm=7`；零循环 2/2/4；同步计数 59/59、intra 30、`asc_lock=0`；`row_panel`/`half_panel` 生成源码逐字节不变；AST 仅 persistent 变（`0f9fcb8b`→`af44f0d5`）。 |
| 精度 | `--level all`：**L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]`（`logs/r3/p2_precision_all.log`；最终文件复跑同结果 `logs/r_final/final_precision_all.log`）。 |
| 实测（同窗口交错 3 轮中位，wl3） | 窗口 `r3_p2`：base 37.707 / p0 35.105 / **p2 34.824**（vs base **−7.65%**，vs p0 −0.80%，p2>p0 配对 2/3）；窗口 `r3_p2_b`：base 37.916 / p0 35.608 / **p2 34.749**（vs base −8.35%，vs p0 −2.41%；p2 r0=40.573 为整机噪声离群，其余 34.587/34.749）；窗口 `r3_p2_c`：base 38.119 / p0 36.923 / **p2 34.842**（vs base **−8.60%**，vs p0 **−5.60%**，3/3 配对更快）；最终窗口 `r_final`：base 37.257 → **final 35.568**（**−4.53%**，3/3 配对更快）。P2 vs P0：3/3 窗口 p2 中位均低于 p0，配对 7/9 更快。 |
| 结论 | **improved（winner）**：grouped 4 个独立窗口（r3_p2 / r3_p2_b / r3_p2_c / r_final）对 baseline 均 ≥3%（−7.65% / −8.35% / −8.60% / −4.53%，12 配对中 11 同向更快）；`--level all` 全过；row/half 生成源码逐字节不变。选 P2 为最终件。 |

**候选 vs current best（Round 3，P2；数据来自 `perf_records.jsonl` 的 `r3_p2`/`r3_p2_b`/`r3_p2_c`/`r_final` 行与 `profiles/r3_p2*/`、`r_final/` 的 `PipeUtilization.csv` 中位；注：`r3_p2_wl3_r2_0base` 与 `r_final_wl3_r1_0base` 的 `PipeUtilization.csv` `aic_time` 出现 ~4000 µs 级 profiler 计数异常，而同目录 `OpBasicInfo` Task Duration 38.235/36.286 µs 正常，该两次 capture 的 pipe 数据判 invalid 不用于 pipe 判读，Task Duration 记录仍有效）**

| 轮次 / 分支 | workload | current best (µs) | 候选 (µs) | Δ | MBU (current best → 候选) | 关键 pipe（current best → 候选，µs） | AIC/AIV max（current best → 候选，µs） | L0 / 精度 | 结论 |
|---|---|---:|---:|---:|---|---|---|---|---|
| R3 P2 P0+局部 zh=16（窗口 r3_p2） | mamba2-grouped-prefill-fp16 | 35.105（P0，同窗） | 34.824 | −0.80%（vs base −7.65%） | 134.41% → 135.50%（base 125.14%→135.50%） | p0→p2：aic 32.60→32.24；mte2 29.52→29.38；fix 27.74→26.93；aiv 32.94→32.61；vec 5.00→5.43；mte3 28.32→27.27；aiv scalar 2.91→2.62 | aic 34.16→33.84；aiv 34.42→34.11 | all pass（9/8/4/10，max_diff=0.125） | improved / winner |
| R3 P2（窗口 r3_p2_b） | mamba2-grouped-prefill-fp16 | 35.608（P0，同窗） | 34.749 | −2.41%（vs base −8.35%） | 132.51% → 135.79%（base 124.45%→135.79%） | p0→p2：aic 32.29→32.08；mte2 29.80→29.18；fix 26.17→26.68；aiv 32.63→32.44；vec 5.00→5.43；mte3 26.79→27.25；aiv scalar 2.93→2.58 | aic 34.36→33.79；aiv 34.72→34.06 | all pass（9/8/4/10，max_diff=0.125） | improved / winner |
| R3 P2（窗口 r3_p2_c） | mamba2-grouped-prefill-fp16 | 36.923（P0，同窗） | 34.842 | −5.60%（vs base −8.60%） | 127.80% → 135.43%（base 123.79%→135.43%） | p0→p2：aic 32.52→32.40；mte2 29.94→29.49；fix 26.91→27.23；aiv 32.78→32.73；vec 5.00→5.43；mte3 27.15→27.80；aiv scalar 2.94→2.65 | aic 35.97→33.91；aiv 36.23→34.18 | all pass（9/8/4/10，max_diff=0.125） | improved / winner |

- 机制判读：P0 把 4 角块 `vec` 从 20.8 µs 压到 5.4 µs，解除 AIV VF 对 `l0c2ub` WAR 槽与 AIV 尾段的拖累（`aic mean 34.7→32.0`、`aiv mean 35.2→32.4`）；P2 再把零写回 store 指令数从 16/任务降到 8/任务（`aiv_scalar 2.93→2.62`、`mte3` 中位下降/波动），代价是零填充 SIMT 字节 2×（`vec 5.0→5.43`，+0.43 µs 很小）。组合后在 P0 已是带宽屋顶（2.0 TB/s 级）的基础上稳定再降 ~1–5%，跨 4 窗口均 ≥3% 对 baseline。
- 未变检查：三个分支均只改 persistent 函数体；`row_panel`/`half_panel`/`v3`/dispatch AST 与生成源码逐字节相同；`--level all` 全过。

## Final Summary

### 最终候选与收束

- 最终件 `perf_opt/SSDChunkCouplingFwdOp.py` 逐字节等于 Round 3 P2（sha `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e`）：= baseline `fbe122d4…` + persistent 函数体的（4 角块 `_corner_epilogue_simd` + 局部 `zh=16` 零写回）。
- 最终件 compile/codegen：`row_panel=53d4d710…`（= baseline）、`half_panel=bd0b7d35…`（= baseline）、`persistent=636251fc…`（改）（`profiles/codegen/final/hashes.json`，`logs/phase0/compile_dump_final.log`）；AST 核对仅 `_ssd_chunk_coupling_kernel_persistent` 变化（`0f9fcb8b…`→`af44f0d5…`），`v3`/`row_panel`/`half_panel`/dispatch 与 baseline 逐字节相同（`logs/r_final/final_identity_check.log`）。
- 最终件精度：`--level all` **L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]`（`logs/r_final/final_precision_all.log`；smoke L0-1/L0-2 通过）。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-780m-fp16 | 5.215 | 5.105 | final_r3_p2_persistent_corner_simd_zh16 |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-2p7b-bf16 | 7.227 | 7.295 | final_r3_p2_persistent_corner_simd_zh16 |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-grouped-prefill-fp16 | 37.257 | 35.568 | final_r3_p2_persistent_corner_simd_zh16 |

- 上表 baseline_us / final_us 为 `profiles/final_table.json` 的同窗口 3 样本中位（均来自 `r_final` 窗口：base 3 样本、final 3 样本；逐样本与 raw_profile_dir 见 `final_table.json`）。`phase=final` 记录每个工作负载恰一条（wl1 5.105 / wl2 7.295 / wl3 35.568 µs，均在最终文件上测得，artifact_path/sha 与最终件一致）；其余 final 臂样本记 `phase=candidate`（同 candidate_id）。`perf_records.jsonl` 共 63 行（append-only，逐采集一行）。
- 最终窗口 Pipe（同最终件，中位）：wl1 aic 3.59→3.56 / aiv 4.03→3.96 / vec 0.49→0.49（生成源码同 sha，噪声）；wl2 aic 5.16→5.46 / aiv 5.50→5.76 / vec 0.60→0.60（同 sha，噪声）；wl3 aic mean **34.73→31.97**（max 36.57→34.60）、aiv mean **35.17→32.42**（max 37.01→34.87）、mte2 29.30→29.39、fix 27.35→27.20、mte1 8.06→8.32、cube 7.98→7.98、**vec 20.83→5.43**、mte3 28.18→27.81、aiv_scalar 1.85→2.65；MBU 126.65% → **132.66%**（带宽 2.03→2.12 TB/s）。
- grouped 跨 4 个独立窗口的最终确认（均在最终/P2 字节上，每窗口 3 轮交错）：

| 窗口 | base (µs) | P0 (µs) | final/P2 (µs) | final vs base | 配对同向 | 备注 |
|---|---:|---:|---:|---:|---|---|
| `r3_p2` | 37.707 | 35.105 | 34.824 | **−7.65%** | 3/3 | 3 臂 base/p0/p2 |
| `r3_p2_b` | 37.916 | 35.608 | 34.749 | **−8.35%** | 2/3 | P2 r0 40.573 离群，另 2 点 34.587/34.749；base 有 1 次 pipe 无效（Task Duration 有效） |
| `r3_p2_c` | 38.119 | 36.923 | 34.842 | **−8.60%** | 3/3 | 3 臂 base/p0/p2 |
| `r_final` | 37.257 | — | 35.568 | **−4.53%** | 3/3 | 最终件复核窗口；base r1 pipe 计数异常（Task Duration 36.286 有效） |
| 合并 | 37.707（中位窗口） | — | 34.842 | **−7.65%** | **11/12** | 4 窗口全部 ≥3% |

- 780m / 2p7b 非回退：生成源码 `53d4d710…` / `bd0b7d35…` 与 baseline 逐字节相同；最终窗口 Δ −2.11% / +0.94%，均在既有 ±5% 窗口噪声内，无代码回退。
- smoke 排除：`ssd-chunk-coupling-smoke-{fp16,bf16}`（Q=64、2 面板、冻结 v3）不采集性能，最终 `--level all` 的 L0-1/L0-2 通过（`precision_pass=true`）。
- 中止原因：**success**（grouped 跨 4 个独立窗口同窗口交错均 ≥3%（−7.65%/−8.35%/−8.60%/−4.53%，11/12 配对同向），`--level all` 全过；780m/2p7b 生成源码逐字节不变、无代码回退；budget 3 分支用满）。
- `perf_feedback.md` **未产出**：设计层双条件不满足——① grouped 已达契约字节下界（256 KB/面板，1:1 读写）且实测 2.03→2.12 TB/s，贴近本机 1:1 混合峰值 2.0–2.15 TB/s，非算法/设计层可解天花板归因；② 无 >2x 结构性缺口（本轮收益来自核内 epilogue 与 store 粒度，已达标），不触发受控逆向反馈。

## 逐项结论（回答工单问题）

| 问题 | 结论 |
|---|---|
| **Phase 0 grouped 诊断** | baseline 37.213 µs（2.03 TB/s / MBU 126.80%）：AIC n11 mean 34.4–36.5 / max 34.8–37.7 µs，mte2 30.2–31.3、fixpipe 26.4–28.1、mte1 8.6–8.9、cube 8.53（mte2+fix≈57–59>aic_time，部分重叠）；AIV n11 mean 34.8–36.9 / max 35.1–38.1 µs，vec **22.2**（旧 SimtVF 4 角块，2.02 µs/任务，58% 占用）、mte3 27.9–28.5（2.55 µs/任务）、scalar 1.6–2.0；每 AIV 每任务 20 条 store（4 角块 + 16 零写回：zc 4+4、zq 8，8 行/条），零写回占 80% 指令数、60% 写字节；persistent 单 L1 输入集（128/512 KB），下一任务 C 半在 band0 末次 MTE1 读后（event 3）、B 半在 a1 后（event 2）、第二半在 band1 后（event 1/0）才可搬；L0 100%、UB 27.6 KB、notify/wait 59/59、intra 30、asc_lock=0。相对 2.0–2.15 TB/s 峰值剩 ~6–11%（2.15 对应 ~35.1 µs），主要可回收项是旧 SimtVF vec（阻塞 FIX→V WAR 槽）与零写回 16 条小 store 发射开销。 |
| **P0 compile/codegen** | 成功；persistent 生成源码 `6cb994a5…`（71,095 B）；`vsts=128`、`simd=401`、`simt` 余 3 个零填充；同步计数/flag 与 base 相同（notify/wait 59/59、intra 30、asc_lock=0）；row_panel `53d4d710…`、half_panel `bd0b7d35…` 逐字节不变；AST 仅 persistent 变。 |
| **P0 精度与 A/B** | `--level all` 全过（9/8/4/10，max_diff=0.125）；wl3 同窗口 `r1_p0` 36.913→34.616（**−6.22%**，3/3 配对）；其余 5 窗口 −9.61%/−6.90%/−6.09%/−3.14%；vec 20.82→5.00 µs、aiv mean 35.28→32.56、aic mean 34.67→32.23。 |
| **P1 compile/codegen** | 成功；persistent 生成源码 `de3983f9…`（22,581 B）；零写回循环 trip 4/4/8→2/2/4、burst 行 8→16；UB 27,648→30,720 B；row/half 生成源码逐字节不变。 |
| **P1 精度与 A/B** | `--level all` 全过（9/8/4/10，max_diff=0.125）；wl3 同窗口 `r2_p1` base 38.504→P1 38.508（**+0.01%**，配对 2/3 更快但中位持平）⇒ config_no_gain（<3%），同窗 P0 仍 34.802 最优；不单独采纳。 |
| **P2 compile/codegen** | 成功；persistent 生成源码 `636251fc…`（71,268 B）；`vsts=128`、`simd=401`、`simt=6`、零循环 2/2/4、同步计数不变、asc_lock=0；row/half 生成源码逐字节不变；AST 仅 persistent 变。 |
| **P2 精度与 A/B** | `--level all` 全过；wl3 三窗口 `r3_p2` −7.65% / `r3_p2_b` −8.35% / `r3_p2_c` −8.60% vs base，final 窗口 `r_final` base 37.257→final 35.568（**−4.53%**，3/3 配对）；vs P0 3/3 窗口中位更低（−0.80%/−2.41%/−5.60%），配对 7/9 ⇒ winner。 |
| **Final 全量复核** | 最终件 = P2（`256677b3…`）；`r_final` 窗口：wl1 5.215→5.105（−2.11%，row_panel 同 sha）、wl2 7.227→7.295（+0.94%，half_panel 同 sha，+5% 内噪声）、wl3 37.257→35.568（−4.53%，persistent 改，跨 4 窗口 ≥3%）；`--level all` 全过、smoke 通过；MBU wl3 126.65→132.66%。 |
| **未变函数证据** | 最终件 AST 函数体 sha（`logs/r_final/final_identity_check.log`）：`v3 7a15ca5e4d06ed7d`、`row_panel 637d6ee80ff14f23`、`half_panel 7b16f5fd0ab948b4`、`dispatch 5dca2ad134d0e8ba` 与 baseline 逐字节相同；只有 `_ssd_chunk_coupling_kernel_persistent` 变化（`0f9fcb8bb49aed1c`→`af44f0d5a5e4448b`）。生成源码 sha：`row_panel 53d4d710…`、`half_panel bd0b7d35…` 与 baseline 逐字节相同；只有 `persistent` 变化（`0e2c6b81…`→`636251fc…`）。 |
| **未做 / 失败项** | 未做：未改 `row_panel`/`half_panel`/`v3`/dispatch；未手写跨核 flag/同步；未改 L0C origin/BL/BM/BN/输出契约；未做 split-K/四带/28 块整面板/旧 c-band/乘法掩码；未改部署 kernel/op/manifest/test/bench/wrapper；未产出 `perf_feedback.md`。未尝试：persistent 任务循环 L1 双槽/静态展开跨任务预取（P0+P1 已达 ≥3% 且预算 3 分支用满；单任务体静态展开 10–11 份会触发 perf12 已见的跨核 flag 槽耗尽，且 L1 双套需 256/512 KB + 运行时分支，风险高，留作后续候选）。异常：`r3_p2_wl3_r2_0base` 与 `r_final_wl3_r1_0base` 的 `PipeUtilization.csv` `aic_time` 出现 ~4000 µs 级 profiler 计数异常（同 capture `OpBasicInfo` Task Duration 38.235/36.286 µs 有效），该两次 capture 的 pipe 数据判 invalid 不用于 pipe 判读，Task Duration 记录保留。 |

## Skill Retrospective

| 现象 | 归因 | 证据 | 建议 |
|---|---|---|---|
| persistent 4 角块从旧 `T.SimtVF` 位与掩码迁到复用 `_corner_epilogue_simd` 后 `aiv_vec 20.8→5.0 µs`、`aiv mean 35.3→32.6`、`aic mean 34.7→32.2`，wl3 跨 6 窗口 −3.1%～−9.6%（同窗口中位），同时 `aiv_scalar 1.8→2.9` | 在带宽屋顶（2.0 TB/s）的 mix kernel 中 AIV VF 仍可成为共同墙：旧 SimtVF 慢会通过 `l0c2ub` 的 FIX→V `intra_wait`（cvh WAR 槽）反压 AIC fixpipe；SimdVF 64-lane 把每行 1 个寄存器完成，释放 AIV 并让 AIC/AIV 重叠 | `profiles/codegen/base/persistent_src.py` vs `p0/`（vsts 128/simd 401）；`r1_p0` PipeUtilization（vec 20.82→5.00）；`perf_records.jsonl` | P 类模式候选：mix 算子即便 MBU>100%，也要检查 AIV 侧 VF（SimtVF）是否通过 FIX→V 同步反压 AIC；跨路径复用已验证的 SimdVF helper 常是低风险高收益（本例 persistent 曾因“故意不动”遗留） |
| persistent 局部 `zh=16` 单独对 base 中性（0.01%），但在 P0 之后叠加为 P2 时 3/3 窗口中位再降 0.8–5.6%、配对 7/9 | 零写回 store 指令 16→8/任务、burst 行 8→16；P0 前旧 SimtVF 2 µs/任务主导掩盖其收益，P0 后 AIV store 发射开销成为可见项；代价是零填充 SIMT 字节 2×（vec +0.43 µs） | `perf_records.jsonl` r2_p1 vs r3_p2*/r_final 行；`profiles/codegen/p1`/`p2` 零循环 4/4/8→2/2/4；`PipeUtilization` aiv_scalar 2.9→2.6 | P/D 类候选：组合前的单点 `config_no_gain` 不代表与已证主优化组合后无效；当主优化改变瓶颈侧（AIV VF→AIV store/AIC）时应复测被掩盖的次级项 |
| 同窗口交错多臂中，`r3_p2_b` p2 r0 出现 40.573 µs（整车离群，其余点 34.6–34.7），基线也有 2 次 capture 的 `PipeUtilization` aic_time ~4000 µs 而 Task Duration 有效 | 单次 msopprof 采集的整机/计数器异常；交错多臂中位 + 配对同向统计可吸收单点离群；pipe 计数异常需按 capture 判 invalid | `profiles/r3_p2_b/*p2`、`r3_p2/*r2_0base`、`r_final/*r1_0base` 的 `OpBasicInfo.csv` vs `PipeUtilization.csv` | R 类规则：继续以 3 轮交错中位 + 配对同向为裁决；同 capture 的 PipeUtilization 量级异常（>100 µs）判 invalid 但保留 Task Duration；单点离群不推翻跨窗口一致性 |
| 本轮每轮只改 persistent 一个函数且未触同步：`asc_sync_notify/wait=59/59`、`intra=30`、`asc_lock=0` 始终不变，未复现 perf12 的 `coh` 双缓冲死锁与 flag 槽耗尽 | 改动限制在掩码 epilogue 与零写回粒度，不改变缓冲版本/跨任务事件协议；生成码同步计数与 base 完全一致 | `profiles/codegen/{base,p0,p1,p2,final}/persistent_src.py` 计数；`--level all` 全过 | R 类规则：在运行时任务循环 kernel 内，优先做不改变缓冲版本与跨任务事件协议的 epilogue/循环 trip 改动；涉及新增缓冲版本（如 cvh/coh 跨任务双缓冲、L1 双槽）前必须先 compile-only 核对 intra 协议与 flag 水位并做小 probe |

### 价值点提案（vp_type + 证据三件套）

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **P：persistent 4 角块掩码 epilogue 由 T.SimtVF 迁 `_corner_epilogue_simd`（复用 cvh0/coh0、cvh1/coh1 静态双缓冲），`aiv_vec 20.8→5.0 µs`、`aiv/aic mean 35.3/34.7→32.6/32.2 µs`，grouped 跨 6 窗口同窗口中位 −3.1%～−9.6%** | P | `profiles/codegen/base/persistent_src.py` vs `p0/persistent_src.py`（vsts 128、simd 401、simt 3 零填充）；`profiles/r1_p0/` PipeUtilization；`perf_records.jsonl` r1_p0/r2_p1/r3_p2* 行 | `_patch_p0_persistent_corner_simd.py` 对 baseline 生成 round1_p0；`compile_dump.py` 复现 persistent sha `6cb994a5…`；`tri_runner.py --workload wl3 --rounds 3 --arms base=… p0=…` | TileLang ascend 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 2026-12-17 |
| **D：grouped persistent P0+P1（SimdVF 角块 + 局部 zh=16）最终跨 4 窗口同窗口交错：−7.65%（3/3）、−8.35%（2/3）、−8.60%（3/3）、−4.53%（3/3），合并 11/12 配对同向；MBU 126.65→132.66%（~2.03→2.12 TB/s），`--level all` 全过；row_panel/half_panel 生成源码逐字节不变** | D | `perf_records.jsonl` 63 行；`profiles/final_table.json`；`profiles/r3_p2*/`、`r_final/`；`logs/r_final/final_precision_all.log`；`logs/r_final/final_identity_check.log` | `_patch_p1_persistent_zh16.py` 对 round1_p0 生成 round3_p2（sha `256677b3…`）；`tri_runner.py --workload wl3 --rounds 3 --arms base=… p0=… p2=…`；`tri_runner.py --workload wl{1,2,3} --rounds 3 --arms base=… final=…` | 同上 |
| **D：persistent 局部 `zh=8→16` 单独对 base 中性（中位 +0.01%，配对 2/3 更快），但叠加在 P0 之后（P2）3/3 窗口中位再降 0.8–5.6%（配对 7/9）；aiv_scalar 2.9→2.6、零循环 4/4/8→2/2/4** | D | `perf_records.jsonl` r2_p1 vs r3_p2*/r_final 行；`profiles/codegen/p1` vs `p2` 零循环 trip；`profiles/r2_p1` vs `r3_p2` PipeUtilization | 同上；`compile_dump.py` 复现 p1 sha `de3983f9…`、p2 sha `636251fc…` | 同上 |
| **R：单次 msopprof capture 的 `PipeUtilization.csv` `aic_time` 可异常到 ~4000 µs 而 `OpBasicInfo` Task Duration 正常（本轮 baseline 2 次）；同 capture 的 pipe 判 invalid、Task Duration 保留** | R | `profiles/r3_p2/r3_p2_wl3_r2_0base/**/PipeUtilization.csv`（aic_time max 4427.6 µs）vs 同目录 `OpBasicInfo.csv`（38.235 µs）；`r_final/r_final_wl3_r1_0base`（4472.9 µs vs 36.286 µs） | 复跑 `tri_runner.py --workload wl3 --rounds 3 --label <lbl> --arms base=…` 并对比两份 CSV | 同上 |
| **C：SSDChunkCoupling grouped persistent 角块 SimdVF + zh=16 案例（perf13）** | C | 上述 P/D/R 全部证据；`profiles/codegen/{base,p0,p1,p2,final}/`；`final_table.json`；最终件 sha `256677b3…` | `examples/ssd_chunk_coupling_perf13/perf_opt/`（patch 脚本、`compile_dump.py`、`tri_runner.py`、`bench_one.py`、`make_records_perf13.py`） | 同上 |

> 写盘边界限定在 `examples/ssd_chunk_coupling_perf13/perf_opt/`，未直接追加到 `.agents/platforms/.../knowledge/*`；`tilelang-skill-evolver` 可原样登记。

## 工件与复现命令

- 最终：`perf_opt/SSDChunkCouplingFwdOp.py`（sha `256677b3…`）。
- 分支与补丁：`SSDChunkCouplingFwdOp_round1_p0.py` / `_patch_p0_persistent_corner_simd.py`；`SSDChunkCouplingFwdOp_round2_p1.py` / `_patch_p1_persistent_zh16.py`；`SSDChunkCouplingFwdOp_round3_p2.py`（对 round1_p0 应用同 patch）。
- 工具：`compile_dump.py`（compile-only 生成码/哈希）、`identity_check.py`（AST 函数体对齐）、`tri_runner.py` / `bench_one.py`（同口径采集）、`summarize_profile.py`、`make_records_perf13.py`（从 OpBasicInfo.csv 生成 records / final_table）。
- 记录与数据：`perf_records.jsonl`（63 行）、`workload_inventory.json`、`profiles/final_table.json`、`profiles/codegen/{base,p0,p1,p2,final}/`、`profiles/base_wl3/`、`profiles/r1_p0/`、`profiles/r2_p1/`、`profiles/r3_p2/`、`profiles/r3_p2_b/`、`profiles/r3_p2_c/`、`profiles/r_final/`、`profiles/*_wl*.json`。
- 日志：`logs/phase0/compile_dump_{base,p0,p1,p2,final}.log`；`logs/r1/{identity_check,p0_precision_all,p0_tri_wl3}.log`；`logs/r2/{identity_check,p1_precision_all,p1_tri_wl3}.log`；`logs/r3/{identity_check,p2_precision_all,p2_tri_wl3,p2_b_tri_wl3,p2_c_tri_wl3}.log`；`logs/r_final/{final_identity_check,final_precision_all,final_tri_wl{1,2,3},make_records}.log`。
- 复现（cwd=`examples/ssd_chunk_coupling_perf13`，先 `source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh` 并导出 `TILEOPS_TASK_DIR=$PWD TMPDIR=/workspace/tmp TMP=/workspace/tmp TEMP=/workspace/tmp TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd13`，采集前清 `/tmp/tileops_msprof_*`）：
  - `/workspace/venv-ascend950/bin/python3 perf_opt/_patch_p0_persistent_corner_simd.py perf_opt/baseline_deployed.py perf_opt/SSDChunkCouplingFwdOp_round1_p0.py`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/_patch_p1_persistent_zh16.py perf_opt/baseline_deployed.py perf_opt/SSDChunkCouplingFwdOp_round2_p1.py`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/_patch_p1_persistent_zh16.py perf_opt/SSDChunkCouplingFwdOp_round1_p0.py perf_opt/SSDChunkCouplingFwdOp_round3_p2.py`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/compile_dump.py perf_opt/SSDChunkCouplingFwdOp.py perf_opt/profiles/codegen/final`
  - `/workspace/venv-ascend950/bin/python3 "$PWD/perf_opt/SSDChunkCouplingFwdOp.py" --level all`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/tri_runner.py --workload wl3 --rounds 3 --label r3_p2_c --arms base="$PWD/perf_opt/baseline_deployed.py" p0="$PWD/perf_opt/SSDChunkCouplingFwdOp_round1_p0.py" p2="$PWD/perf_opt/SSDChunkCouplingFwdOp_round3_p2.py"`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/tri_runner.py --workload wl{1,2,3} --rounds 3 --label r_final --arms base="$PWD/perf_opt/baseline_deployed.py" final="$PWD/perf_opt/SSDChunkCouplingFwdOp.py"`
  - `/workspace/venv-ascend950/bin/python3 perf_opt/make_records_perf13.py`（仅首次生成，后续只能 append）

## 生产采纳与 3 次中位（2026-12-17，post-Stage4）

- **采纳对象**：`perf_opt/SSDChunkCouplingFwdOp.py`（perf13 final，sha `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e`）→ 部署生效件 `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`（sha 相同；`cmp` 通过）。
- **备份**：旧部署件（sha `fbe122d4e88a43219fa8b0303fcb6cf421d59b6b5f1b360053d067212c71847b`）已备份到 `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/history_version/_ssd_chunk_coupling_kernel_pre_perf13.py`（sha `fbe122d4…`，`cmp` 通过）。采纳记录：`logs/prod_adopt/adopt_copy.log`。
- **回归**：
  - `pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q` → **8 passed, 4 deselected**（rc=0，`logs/prod_adopt/pytest_mamba.log`）。
  - 部署件 `--level all` → **L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`，`[PRECISION_PASS]`（rc=0，`logs/prod_adopt/deployed_precision_all.log`）。
- **三次单算子生产 msprof 报告**（顺序执行，保持新 run-id 目录、未覆盖旧报告；每次前清 `/tmp/tileops_msprof_*`，`TMPDIR=/workspace/tmp`，`TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling`，`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd13`）：
  - 命令（cwd=`examples/TileOPs`）：`/workspace/venv-ascend950/bin/python3 -m tileops.reporting.cli run --op SSDChunkCouplingFwdOp --prof-mode msprof --pytest-arg=-k --pytest-arg=ssd_chunk_coupling`
  - 三次均 `status=passed`、correctness **8/8 passed**、`invalid=0`、`blocked=0`、`profiler_valid=true` 3/3；`acceptance_summary` 的 MFU 3/3 `failed` 均为 `class=memory` 的正常上限（`memory-bound: MFU is capped at AI/balance = 13.54% by HBM bandwidth`），非性能/精度失败。

| 次序 | run-id | 报告目录（保留交付） | 日志 |
|---|---|---|---|
| #1 | `20261217_070307_284283_SSDChunkCouplingFwdOp` | `examples/TileOPs/reports/tileops/20261217_070307_284283_SSDChunkCouplingFwdOp/` | `logs/prod_adopt/report_run_1.log` |
| #2 | `20261217_070413_567020_SSDChunkCouplingFwdOp` | `examples/TileOPs/reports/tileops/20261217_070413_567020_SSDChunkCouplingFwdOp/` | `logs/prod_adopt/report_run_2.log` |
| #3 | `20261217_070519_914427_SSDChunkCouplingFwdOp` | `examples/TileOPs/reports/tileops/20261217_070519_914427_SSDChunkCouplingFwdOp/` | `logs/prod_adopt/report_run_3.log` |

**逐次逐 case 数值（`t_op_us` / MBU（`mu_value`，对名义 1.6 TB/s）/ MFU）**

| 次序 | mamba2-780m | mamba2-2p7b | mamba2-grouped-prefill |
|---|---|---|---|
| #1 | 5.211 / 50.306% / 6.814% | 7.658 / 68.463% / 9.273% | 34.888 / 135.250% / 18.320% |
| #2 | 5.132 / 51.080% / 6.919% | 7.287 / 71.948% / 9.745% | 35.874001 / 131.532% / 17.816% |
| #3 | 5.143 / 50.971% / 6.904% | 7.336 / 71.468% / 9.680% | 35.192001 / 134.081% / 18.161% |
| **3 次中位** | **5.143 / 50.971% / 6.904%** | **7.336 / 71.468% / 9.680%** | **35.192001 / 134.081% / 18.161%** |

- 逐次 MBU 汇总：算术平均 MBU #1 **84.67%** / #2 **84.85%** / #3 **85.51%**；加权 MBU（总字节 88,080,384 B / 每次三 case 总时延 47.757 / 48.293001 / 47.671001 µs，再除名义 1.6 TB/s）#1 **115.27%** / #2 **113.99%** / #3 **115.48%**。
- 3 次中位汇总：算术平均 MBU = (50.971 + 71.468 + 134.081)/3 = **85.51%**；加权 MBU = 88,080,384 B / (5.143 + 7.336 + 35.192001 = 47.671001 µs) / 1.6 TB/s = **115.48%**；grouped 中位达成带宽 75,497,472 B / 35.192001 µs = **2.145 TB/s**。
- grouped 三次均带 `bandwidth-above-nominal-hbm(1.6): measured 1:1 mixed peak ~2.0-2.15 TB/s on this part (no L2 step in a 1.57x-L2 capacity sweep); not a defect` 注记（MBU >100% 来自名义 1.6 TB/s 分母口径，非缺陷；3 次中位 2.145 TB/s 位于该实测混合峰值带内）；780m/2p7b 无该注记。MFU 的 `AI/balance = 13.54%` 上限注记三次 3/3 均在。

**与旧 6 次中位（部署基线 `fbe122d4`：5.0485 / 7.3535 / 38.616 µs，MBU 51.93 / 71.30 / 122.22，算术 81.82 / 加权 107.90）对比**

| case | 旧 6 次中位 t_op / MBU / MFU | 新 3 次中位 t_op / MBU / MFU | t_op 变化 | MBU 变化 | MFU 变化 | 新 3 次范围 |
|---|---|---|---|---:|---:|---:|---|
| mamba2-780m | 5.0485 µs / 51.93% / 7.054% | **5.143 µs / 50.971% / 6.904%** | +1.87%（+0.0945 µs） | −0.96 pp | −0.15 pp | 5.132–5.211 |
| mamba2-2p7b | 7.3535 µs / 71.30% / 9.586% | **7.336 µs / 71.468% / 9.680%** | −0.24%（−0.0175 µs） | +0.17 pp | +0.09 pp | 7.287–7.658 |
| mamba2-grouped-prefill | 38.616 µs / 122.22% / 16.204% | **35.192 µs / 134.081% / 18.161%** | **−8.87%**（−3.424 µs） | **+11.86 pp** | +1.96 pp | 34.888–35.874 |

- **回退判断**：
  - **grouped 明确提升**：−8.87%，新 3 次范围 34.888–35.874 µs 全部低于旧 6 次范围 37.532–39.723 µs；MBU 122.22→134.081%，带宽 1.955→2.145 TB/s（+9.7%）。
  - **780m**：3 次中位 5.143 µs 比旧 6 次中位 5.0485 µs 高 1.87%，但 `row_panel` 生成源码 `53d4d710…` 与旧部署件逐字节相同（perf13 未改 row_panel），且 5.143 落在旧 6 次范围 4.999–5.556 内、新 3 次范围 5.132–5.211（±1.6%），判定为生产窗口噪声、**无代码回退**。
  - **2p7b**：3 次中位 7.336 µs 比旧 6 次中位 7.3535 µs 低 0.24%，`half_panel` 生成源码 `bd0b7d35…` 与旧部署件逐字节相同，属噪声平区、**无回退**。
  - 汇总：算术平均 MBU 81.82→**85.51%**（+3.69 pp）；加权 MBU 107.90→**115.48%**（+7.58 pp）。
- **perf_records 回写**：`append_production_perf13.py` 向 `perf_opt/perf_records.jsonl` **append-only** 追加 **9 行** `phase=merged`（3 次报告 × 3 tune case；总行数 63→72，原 63 行 sha `b8cc3c68…` 追加前后不变；`artifact_sha256=256677b3…`，`candidate_id=final_r3_p2_persistent_corner_simd_zh16`，`parent_id=r1_p0_persistent_corner_simd`，含 `adoption_run` / `duration_us` / `mbu_percent` / `mfu_percent` / `acceptance_notes` / `msprof_raw_path` / `report_status=passed`）。`statectl gate 4 --dir examples/ssd_chunk_coupling_perf13` 复核仍 `pass=true`。
- **遗留 / 分母口径**：无 GPU 同 shape 对照（既有排除项，需 GPU 机器）；MBU 分母仍为名义 1.6 TB/s（grouped >100% 报告自带实测混合读写峰值 ~2.0–2.15 TB/s 注记，本轮 grouped 中位 2.145 TB/s 已贴近该带上沿）；MFU 因 HBM 带宽上限固定 13.54% cap（memory-bound，非缺陷）；780m 生产 3 次中位较旧 6 次中位 +1.87% 属同源码窗口噪声（旧范围覆盖该值），若需更窄置信区间建议追加生产样本。
- **未改**：op / manifest / test / bench / wrapper / 团队仓均未改；仅覆盖部署 kernel 并新增其 `history_version` 备份。
- Raw logs：`logs/prod_adopt/adopt_copy.log`、`pytest_mamba.log`、`deployed_precision_all.log`、`report_run_1.log`、`report_run_2.log`、`report_run_3.log`、`append_records.log`。
