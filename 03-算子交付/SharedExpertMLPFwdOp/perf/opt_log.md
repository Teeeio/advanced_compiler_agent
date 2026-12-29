# SharedExpertMLPFwdOp — Stage 4 Round 4: persistent round-robin grid（区域化第二轮）

主目标 `4096×7168×2048`（MFU 85.5% → **90.74%**），次目标 `32×7168×2048`（MBU 86.1% → 86.8%，未达 91%，
已定量证明为设备地板，见 §11）。护栏：`512×7168×18432` **−3.34%（不回退，反而变快）**，`1×7168×18432`
−0.18%，`32×5120×1536` −1.23%，全部在噪声带内或无回退。

---

## 1. 合法 A/B 对象（每轮重新核验）

| 项 | 值 |
|---|---|
| baseline 路径 | `examples/TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py` |
| baseline sha256（本轮开工 + 每次采集前） | `3c5df0fd883819fb59002c1a06029f0b24aa493d78e6dcd0db91f09819cfc5a8` |
| 为什么它是唯一合法对象 | wrapper `shared_expert_mlp.py:87` 的 active source 就是它（`SharedExpertMLPKernel = _PerfOptSharedExpertMLPKernel`），也就是生产 report 今天实际测的那份 |
| 本地只读副本 | `perf_opt/_baseline_r0.py`（同 sha256，供 bit-identity / 分支派生） |
| 最终产物 | `perf_opt/SharedExpertMLPFwdOp.py` sha256 `547ff73b151d7336982122dc87410eb6fa56f21b435fbb460fcfe1c960e9d02e` |

采集命令统一在 `examples/TileOPs` 语义下、经 `harness/capture.py`（msopprof，1 次算子调用/采集，
`--repeats 3` 取每 launch 中位，T_op = 全部 launch 之和）。环境：
`source .agents/platforms/toolchains/ascend/env-950pr.sh`、`TMPDIR=/workspace`、
`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-se4`。裁决口径 = `Task Duration(us)`（与生产
report 的 `t_op_us` 同源）。

---

## 2. Performance Test Data（baseline = `phase=baseline`，round 0）

| workload | 区域 | T_op (µs) | gate/up (µs) | down (µs) | 其它 | gate/up 波次 | down 波次 | gate/up K-step | down K-step |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| ds-v3-t4096 | prefill | **1107.553** | 738.352 | 369.201 | — | 256/28 = 9.14 → **10** | 448/28 = **16.00** | 7168/128 = 56 | 2048/128 = 16 |
| kimi-k2-t512 | prefill | **1176.196** | 808.515 | 367.681 | — | 288/28 = 10.29 → 11 | 56/28 = **2.00** | 56 | 18432/128 = 144 |
| ds-v3-t32-bf16 | decode | **65.029** | 44.118 | 20.911 | — | 16 → **1** | 28 → **1** | 56 | 16 |
| ds-v3-t32-fp16 | decode | **64.628** | 43.731 | 20.897 | — | 16 → 1 | 28 → 1 | 56 | 16 |
| glm45-t32 | decode | **37.085** | 23.910 | 13.175 | — | 24 → 1 | 20 → 1 | 40 | 12 |
| kimi-k2-t1 | tiny | **533.606** | 354.273 | 175.399 | silu_mul 3.934 | 144 → 6 | 28 → 1 | 56 | 144 |

原始证据：`profiles/r0-baseline/<workload>/{summary.json,raw_run0..2}`；stdout：
`logs/r0-baseline/<workload>.log`。每行的 `duration_us` 与 `msprof_raw_path` 见
`perf_records.jsonl`（round 0，`phase=baseline`）。

### 2.1 设计估算 vs 实测（D-2 回填）

DESIGN.md（`examples/shared_expert_mlp/_gemm_basic_kernel/DESIGN.md` §1.6.0）的「设计期估算」行
标 **「估算下界: 待核验」**（缺 HBM 有效带宽与 Cube 峰值吞吐的实测常数），只给出流量项
（decode 63.6 MB / prefill 151.0 MB，ideal = A+B+C 各一遍）。因此本轮补上的是**常数回填 + 定量下界**：

| 项 | 设计估算 | 实测（本任务回填） | 偏差/说明 |
|---|---|---|---|
| Cube 有效峰值 | 名义 378 TF/s（未核验） | **357–366 TF/s**（256×256×128 平铺 loop 外推 `s = 1.257–1.263 µs/step`） | 名义的 94–97% |
| L1 填充聚合带宽 | 未给 | **2.87–3.6 TB/s**（`mte2bw 101–129 GB/s × 28`） | 与 `CONST-950-gemm-mte2-burst` 一致 |
| HBM 有效带宽 | 未给 | **1.48 TB/s**（kimi-k2-t1：792.8 MB / 532.7 µs，mte2 = 0.997） | MBU 分母 1.6 TB/s 的 92.5% |
| prefill 流量 | ideal 151.0 MB | **gate/up 1.88 GB + down 0.94 GB**（块级放大） | **12.4x / 6.2x**（沿用上一轮结论） |
| t4096 下界 | 待核验 | **970 µs**（= 21504 tile-step / 28 核 × 1.257 µs，无量化、无每 tile 固定开销） | 本轮实测 1051.6 = 下界 +8.4% |

失准项仍是**流量项**（roofline 用 ideal 流量）；容量项与发射项与设计一致。该行是本轮「85%→90.7%」
定量归因的基准（§5）。

---

## 3. 现象分析：把 1107.6 拆成「工作」与「开销」

先看表（数据来自 `profiles/r0-baseline/ds-v3-t4096/summary.json` 与 r1 各 summary）：

| 组成 | 实测 (µs) | 纯工作 (µs) | 开销 (µs) | cube ratio | mte2 ratio | mte2bw |
|---|---:|---:|---:|---:|---:|---:|
| gate/up（256 tile = 9.14 波 → 10 波） | 738.352 | 646.6 | **91.8**（量化 60.7 + 每 tile 固定 29 + 其它） | 0.967 | 0.880 | 109 GB/s |
| down（448 tile = 16.00 波） | 369.201 | 323.3 | **45.9**（每 tile 固定 2.95 µs × 16） | 0.887 | 0.685 | 129 GB/s |
| 合计 | **1107.553** | **970.0** | **137.6** | | | |

两个 launch 都**精确落在 128 FLOP/B 的双管平衡点**（`bm·bn/(bm+bn) = 128`，L0C 256 KiB 上限），
`mte2bw` 也已是 258/256 B 行长的最优形态 → **tile / ns / bk 参数空间在上一轮已被证伪**
（`family_no_gain`，8 个候选全部 ±1.5% 内）。所以本轮只剩两类可攻目标：

1. **每 tile 固定开销 `c`**（75 µs）：`grid = tiles` 时每块都要付一次「K 循环前言 + fixpipe 排空」。
   上一轮用 `nsub`（一个 block 串行做多个 tile、`T.serial` 包 `T.Pipelined`）只拿到 −2.7%，
   于是被记成「不可摊薄」。**本轮假设它可摊薄的机制是：把 buffer 提到 task 循环之外后，
   tile n+1 的首次填充与首次 GEMM 可以和 tile n 的排空重叠**（PL-950-persistent-grid-round-robin
   的「跨任务软件流水」，那条目在 chunk-coupling 上实测 −18~22%）。
2. **波次量化**（gate/up 60.7 µs）：256 tile / 28 核 = 9.14 → 10 波，最后一波只有 4 块。
   均匀 tile 下 `(4096/bm)·(2048/bn) ∈ {256, 512}`，**不可能凑成 252/224**（4096/bm ∈ {8,16,32}，
   2048/bn ∈ {8,16,32}），所以这一项只能靠尾波 split-K（改累加顺序 = 改数值路径）或异构 grid，
   本轮按「不允许改数值路径」放弃，见 §11。

---

## 4. Iteration Log

### 4.1 Round 1 — 持久化轮转取号（R6）：结构性生效，−56 µs

**base** = `_baseline_r0.py`（`phase=baseline`）。三个分支从同一 base 派生，每个只改**一个**结构性优化点
（geometric grid 组织），其余（tile/ns/bk/fuse_silu/区域分派/数值）逐字复制：

| 分支 | 单点改动 | gate/up (µs) | down (µs) | T_op (µs) | vs base |
|---|---|---:|---:|---:|---:|
| base | — | 738.352 | 369.201 | 1107.553 | — |
| `_r1_down_persist.py` | down 用 `grid=28` + `pid = bid + w*28` | 739.063 | **347.331** | 1086.394 | **−21.2 (−1.91%)** |
| `_r1_gu_persist.py` | gate/up 用 `grid=28` + 轮转 | **703.393** | 369.982 | 1073.375 | **−34.2 (−3.09%)** |
| `_r1_struct.py` | 两者同时（= 最终形态） | **704.046** | **347.598** | **1051.644** | **−55.9 (−5.05%)** |

两分支**可加**（−21.2 + −34.2 ≈ −55.9），互不干扰 → 采纳入同一 `@T.prim_func`（就是最终文件）。
证据：`profiles/{r1-down-only,r1-gu-only,r1-persist}/ds-v3-t4096/summary.json`、
`logs/r1-*/`；`perf_records.jsonl` 的 3 条 `candidate/r1` 行。

**为什么这次有效、上一轮 `nsub` 只 −2.7%**：`nsub` 用 `T.serial` 把 `T.Pipelined` 包起来，但没有把
`nlocal` 做成「每核 16 个任务」的**满长度**任务循环，也没有把 28 块固定下来（448→112 块 = 4 波，
每个 block 只有 4 个 tile、3 个边界可重叠），而且没有消掉波间派发间隙。本轮 `nlocal = 16`
（down）/ 9–10（gate/up），可重叠的边界从 3 个涨到 15 个，并且 `grid = 28` 让波间派发变成
块内循环。**修正上一轮结论：`c` 不是不可摊薄，而是「每 tile 只摊一次、须用跨任务软件流水摊」**。

**每 tile 固定开销的实测残值**（`T = waves × (steps·s + c)`，s 由平铺 loop 外推 1.257 µs）：

| launch | base (µs/block) | final (µs/block) | c_base | c_final | 摊薄比例 |
|---|---:|---:|---:|---:|---:|
| down（16 step/block） | 23.08 | 21.72 | 2.95 µs | **1.62 µs** | **45%** |
| gate/up（56 step/block） | 73.84 | 70.40 | 2.90 µs | **≈0 µs** | **100%** |

gate/up 的 `c` 被完全摊掉（`10 × 56 × 1.257 = 704.0` = 实测 704.0），down 还剩 1.62 µs/tile
—— 那是 L0C 累加器被 fixpipe 排空阻塞的部分（见 §4.2 的失败尝试）。

### 4.2 Round 1b — down 的 L0C→UB 暂存（失败：工具链不支持，非性能问题）

**单点假设**：把 `T.copy(c0, C[...])` 拆成 `T.dual_copy(c0, ub_bf16)` + `T.dual_copy(ub, C)`，
让累加器在「片上读」后立刻释放，GM 写与下一个 task 的 K 循环重叠，吃掉剩下的 1.62 µs/tile
（约 26 µs）。分支 `_r2_down_ub1.py` / `_r2_down_ub2.py`（1 / 2 个 buffer version）。

**结果**：编译期拒绝 ——
`dual_copy: src dtype (float32) != dst dtype (bfloat16). Type conversion during cc->ub dual-destination
copy is NOT supported on dav-950. Use a separate copy or cast inside a VF block instead.`

fp32 中间态放不下（256×256 fp32 = 256 KiB > UB 248 KiB，双版本更不可能），所以该路在本工具链下
**不可实现**，已登记能力缺口（§12，`capability-gaps.md`）。回滚，无 artifact 变更。

### 4.3 Round 2 — 次目标 `32×7168×2048` 的三组 decode 配置（`config_no_gain`）

**base** = current best（`SharedExpertMLPFwdOp.py`，64.260 µs）。每分支只改一个 decode 区域键，
同一个 base 派生，全部在 `ds-v3-t32-bf16` 上按平台口径复测：

| 分支 | 单点改动 | gate/up (µs) | down (µs) | T_op (µs) | vs current best |
|---|---|---:|---:|---:|---:|
| current best | — | 43.620 | 20.640 | **64.260** | — |
| `r2-guns2` | `gu_ns 3→2`（流水更浅、ramp 更短） | 43.7 | 20.6 | 64.663 | +0.6%（平） |
| `r2-dnns4` | `down_ns 3→4`（更多在飞 DMA） | 43.7 | 20.7 | 64.667 | +0.6%（平） |
| `r2-guns2-dnns4` | 两者组合 | 43.9 | 21.0 | 65.164 | +1.4%（差） |

全部 ≤ 噪声阈值 → **rollback**，`tuning_status=no_gain`。证据：`profiles/r2-*/ds-v3-t32-bf16/`、
`perf_records.jsonl` 的 3 条 `candidate/r2` 行。

> 说明：更早一轮 **wall clock** 筛（`harness/sweep.py`，40 reps）曾给出 `down_ns=4 → 56.9 µs`
> 的假信号，同一脚本对 `{}` 的前后两次读数是 61–62 / 57.4 µs，**漂移 6% > 待测差异**。
> 小 kernel（<70 µs）必须直接上平台口径，wall clock 只能用来排序、不能用来裁决
> （R-950-HARNESS-SELF-LOCATING 的同类教训，见 §10 VP 表）。

### 4.4 合并后的全量复测与非回退检查（current best 更新前）

合并形态（= 最终文件）在**本 kernel 的全部 tune workload** 上复测（§6 的 final 表），并跑
smoke/skip 精度（26 例全过，§5）。逐项非回退检查：

| workload | 回退阈值 | 实测 Δ | 结论 |
|---|---:|---:|---|
| kimi-k2-t512 | >2% 判回退 | **−3.34%** | 通过（反而变快：288 tile = 10.29 波也吃到跨任务流水） |
| kimi-k2-t1 | >2% 判回退 | −0.18% | 通过（144 → 6 波，`grid>28` 生效，结构变化但时间不变：纯 HBM 流） |
| glm45-t32 | 不动 | −1.23% | 通过（grid 20/24 ≤ 28 → 结构完全不变，纯噪声） |
| ds-v3-t32-bf16/fp16 | ≤61 µs 目标未达 | −1.18% / −0.42% | 通过非回退（grid ≤28 → 结构不变）；目标未达见 §11 |

---

## 5. 精度回归

| 阶段 | 内容 | 结果 |
|---|---|---|
| 每次合并前 | `_r1_struct.py --level L0`（10 例，含两个 dtype 与 tail） | 10/10 pass，`[PRECISION_PASS]` |
| 最终文件 | `SharedExpertMLPFwdOp.py --level all`（L0 10 + L1 7 + L2 3 + boundary 6 = **26 例**） | **26/26 pass**，`logs/final/final_precision.log` |
| 最终文件 | op 级回归（`harness/op_regression.py`：manifest 6 例 + full 8 例 + smoke 3 例，走 `SharedExpertMLPFwdOp` 的 workload 对象与 `moe_close` 策略） | **17/17 pass**，`logs/final/op_regression.log` |
| 数值路径是否改变 | **否**（逐位相同） | `harness/bit_identity.py`：5 个 workload（4096 / t512 / t32-bf16 / glm45 / t1）**`max|Δ| = 0.000e+00`**、dtype 相同、`resolved_config` 逐键相同 |

容差沿用 Stage 3（atol=1e-2、rtol=1e-2、NSE ≤ 1e-4），最终文件的最大偏差与 baseline 一致
（如 4096：max_diff 5.000e-01、nse 4.18e-08）。

---

## 6. Final Summary

### Final Performance Test Data

全部来自同一 final 候选 `r6-persist-merged`（artifact sha256 `547ff73b…`）：

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| shared_expert_mlp | ds-v3-t4096 | 1107.553 | 1051.644 | r6-persist-merged |
| shared_expert_mlp | kimi-k2-t512 | 1176.196 | 1136.919 | r6-persist-merged |
| shared_expert_mlp | ds-v3-t32-bf16 | 65.029 | 64.260 | r6-persist-merged |
| shared_expert_mlp | ds-v3-t32-fp16 | 64.628 | 64.355 | r6-persist-merged |
| shared_expert_mlp | glm45-t32 | 37.085 | 36.629 | r6-persist-merged |
| shared_expert_mlp | kimi-k2-t1 | 533.606 | 532.651 | r6-persist-merged |

派生指标（同一组 final 记录）：

| workload_id | 提升 | MFU | MBU |
|---|---:|---:|---:|
| ds-v3-t4096 | **−5.05%** | **90.74%** | 14.2% |
| kimi-k2-t512 | **−3.34%** | **94.38%** | 46.5% |
| ds-v3-t32-bf16 | −1.18% | 11.6% | **86.79%** |
| ds-v3-t32-fp16 | −0.42% | 11.6% | 86.71% |
| glm45-t32 | −1.23% | 10.9% | 81.8% |
| kimi-k2-t1 | −0.18% | 0.39% | 93.0% |

MFU = `(6·T·S·H + 6·T·S) / (T_op · 378e12)`；MBU = `bytes / (T_op · 1.6e12)`（与生产 report 同式，
用 kimi-k2-t1 的 93.0% 对齐基准 93.14% 验证）。逐 launch 分解与 raw profile：
`profiles/final-r6/<workload>/{summary.json,raw_run0..2}`，`perf_records.jsonl` 的 6 条
`final/r2` 行（同一 artifact sha256 `547ff73b…`）。

| workload | final gate/up | final down | 其它 |
|---|---:|---:|---:|
| ds-v3-t4096 | 704.046 | 347.598 | — |
| kimi-k2-t512 | 770.106 | 366.813 | — |
| ds-v3-t32-bf16 | 43.620 | 20.640 | — |
| ds-v3-t32-fp16 | 43.378 | 20.977 | — |
| glm45-t32 | 23.715 | 12.914 | — |
| kimi-k2-t1 | 352.047 | 176.726 | silu_mul 3.878 |

### 目标达成情况

| 目标 | 要求 | 实测 | 结论 |
|---|---|---|---|
| 4096 MFU | ≤1075 µs (≥89%)，最好 ≤1066 (90%) | **1051.644 µs / 90.74%** | **达成（含"最好"档）** |
| 32×7168×2048 MBU | ≤61 µs (≥91%) | 64.260 µs / 86.79% | **未达**，已定量证明为设备地板（§11） |
| 512 不回退 | ≤2% | −3.34% | 达成 |
| 1×7168×18432 | 不动 | −0.18% | 达成 |
| 32×5120×1536 | 不动 | −1.23% | 达成（结构未变） |
| 数值语义 | bf16/fp16 不变、不改数值路径 | 逐位相同（max|Δ|=0） | 达成 |
| 不新增 launch | 4096 不许加 launch | **launch 数 2 → 2**（未变） | 达成 |

### 中止条件

`success`（主目标达成）+ `plateau`（次目标的 decode 配置空间 3 分支全平，且结构性候选
"更多 stream" 受 2048/64=32 无法均分 28 核的硬约束封死，见 §11）。未触发 `[DESIGN_LIMIT]`（§9）。

---

## 7. Autotune Log

本轮**未使用** autotune：可搜索的参数空间（tile / ns / bk）在上一轮已被 8 个候选证伪为
`family_no_gain`，本轮改动是结构性的（grid 组织），没有参数网格可搜。decode 区域的 3 个配置点
用穷举而非 autotune 覆盖（§4.3）。

---

## 8. 最终文件形态（供 wrapper 切换块引用）

- 默认常量未变：`TUNED_BLOCK_M=256 / TUNED_BLOCK_N=256 / TUNED_BLOCK_K=128 / TUNED_NUM_STAGES=3 /
  TUNED_SPLIT_K=1`（wrapper 的成对引用无需改动）。
- 新增模块级常量 `PERSIST_CORES = 28`：任何 `tiles > 28` 且 `split_k == 1` 的 GEMM launch 用
  `grid = 28` + 轮转取号；`tiles ≤ 28`（decode 全系、glm45、所有 tail 形状）**编译期走原来的
  `grid = tiles`**，两条形态各自独立编译（`lru_cache` per-shape），调用路径零成本。
- 条件路径只放在 `@T.prim_func` 内/编译期常量选择，**未新增** Python factory、op 层或 wrapper 分派。

---

## 9. 设计层天花板判定（未触发 `[DESIGN_LIMIT]`）

按 `_shared/standards/perf-feedback.md` §1 两条：

1. **设计层归因**：不成立。主目标已在同一下界模型内达成（970 µs 工作 + 81 µs 量化/排空），剩余
   86 µs 是「28 核与 256 tile 的整数关系」和「L0C 累加器排空」，属实现层，不是 DESIGN 的算法/选型假设。
2. **结构性加速 > 2x 或与假设矛盾**：不成立。任何剩余改动的量级是 86 µs / 1051 µs = 8%，
   远小于 2x；也未推翻 DESIGN 的任何定量假设（§2.1 的偏差项"流量"上一轮已记录）。

→ **不产出 `perf_feedback.md`**，信号 `none`。

---

## 10. 剩余差距定量归因（供下一轮/下次任务直接接续）

### 10.1 `4096×7168×2048`：1051.644，下界 970，差 **81.6 µs（8.4%）**

| 项 | 量 | 依据 |
|---|---:|---|
| gate/up 尾波（256 tile = 9.143 → 10 波，末波只 4 块） | **60.3 µs** | `(10 − 9.143) × 70.4 µs/波`；均匀 tile 下块数只能是 256/512，凑不出 252/224 |
| down 累加器排空（16 tile × 1.62 µs） | **25.9 µs** | `c` 从 2.95 摊到 1.62，余下被 `fixpipe` 阻塞；`dual_copy` 不支持 fp32→bf16（§4.2） |
| gate/up 每 tile 固定开销 | **≈0** | 已完全被跨任务流水吃掉 |
| 合计 | 86.2（实测差 81.6，模型闭合误差 5%） | |

两条都属"改结构但要付代价"：尾波只能靠 split-K 部分和（改累加顺序 = 改数值路径 → 本任务禁止）
或异构 grid（同一 kernel 内 bm 128/256 两个运行时分支 + 双份 epilogue 编译），后者的
`dual_copy` 需要静态 extent，风险高、收益 35 µs（3.3%）。

### 10.2 `32×7168×2048`：64.260，目标 61.3（91% MBU），差 **2.9 µs（4.5%）**

| 项 | 量 | 依据 |
|---|---:|---|
| 必须搬运的权重 | 89.26 MB | `2SH + H·S` = 58.72 + 29.36 MB（+A/C 0.7 MB） |
| 设备 HBM 实测顶 | **1.48 TB/s** | kimi-k2-t1：792.8 MB / 532.65 µs，`mte2=0.997` |
| 纯流式地板 | 60.3 µs | 89.26 MB / 1.48 TB/s；此时 MBU = 92.5%（**91% 只差 1.5%**） |
| 两次 launch（依赖强制） | +2.7~5.4 µs | gate/up → down 有全量激活依赖；`CONST-950-kernel-launch-floor-48blk` |
| gate/up 的 stream 上限 | 16 块 × 96 GB/s = 1.54 TB/s | N=2048 / bn 128 = 16 tile；bn 64 → 32 tile 无法均分 28 核（实测 32 块 = 2 波，+24%） |
| 实测达成 | gate/up 1.36 TB/s、down 1.45 TB/s | `mte2_ratio 0.971 / 0.944` |

→ 目标 61.3 µs 需要**含两次 launch 的 1.456 TB/s 持续带宽**，而单条 launch 的实测顶是 1.45–1.48；
即缺口不足 2% 但正好跨在设备屋顶上。**结论：该 target 不可达**，可达区间 63.5–65 µs（86.5–88% MBU）。
除非允许"单 launch 融合 gate/up+down"（需 grid 级 barrier，本工具链未认证）或降低 HBM 流量
（数学上不可能，权重必须读一遍）。

---

## 11. Skill Retrospective

| ID | vp_type | 内容 | 证据三件套 |
|---|---|---|---|
| VP-950-GEMM-PERSIST-TILE-LOOP | **D**（代价常数修正） | **推翻"每 tile 固定开销不可摊薄"**：`c` 可按「每 tile」摊掉 45–100%，条件是**一个 block 连续跑长任务循环**（down 16 个 tile、gate/up 9–10 个）且 buffer 在循环外。down `c` 2.95 → 1.62 µs（−45%），gate/up `c` 2.90 → ≈0（−100%）；整算子 1107.6 → 1051.6（−5.05%）。上一轮 `nsub=2/4` 只 −2.7% 是因为每个 block 只有 4 个 tile（仅 3 个可重叠边界）+ 波间派发未消 | evidence: `opt_log.md` §4.1 的 `T = waves·(steps·s + c)` 拟合表、`profiles/r1-*/ds-v3-t4096/summary.json`；repro: `repro/PL-950-persistent-gemm-tile-loop.py`（已跑）；toolchain_stamp: `7a52f2f1…` |
| VP-950-DUALCOPY-NO-CAST | **D**（能力缺口） | `T.dual_copy` 在 dav-950 上**不支持 L0C(fp32)→共享(bf16) 的类型转换**（编译期报错原文见 §4.2），所以"L0C→UB 暂存 + 双缓冲写回"这条路走不通；fp32 中间态因 256×256×4 = 256 KiB > UB 248 KiB 也不可行 → down 的累加器排空（1.62 µs/tile）在本工具链内无解 | evidence: `logs/r2-ubstage/`（编译报错）、`_r2_down_ub1.py`；repro: `repro/TRAP-950-dualcopy-no-cast.py`；toolchain_stamp: `7a52f2f1…` |
| R-950-SMALL-KERNEL-NO-WALLCLOCK | **R**（流程规则） | <70 µs 的 kernel 不得用 wall clock 裁决：同一 `sweep.py --kind op` 对同一 config 的前后两次读数差 **6%**（61–62 vs 57.4 µs），比待测差异大，曾伪造出 `down_ns=4` 的 −7% 假信号；必须直接走平台 `Task Duration` | evidence: §4.3 注、`logs/r2-t32-*`；repro: 无（流程项） |
| C-950-shared-expert-mlp-persist | **C**（案例索引） | 该算子第四轮：有效手段 = **持久化轮转取号（R6，−5.05%）**；无效手段 = decode 的 ns 配置（3 分支全平）、L0C→UB 暂存（工具链不支持）；不可达目标 = t32 的 61 µs（设备 HBM 顶 + 双 launch）。分区域调派仍按 M（tiny/decode/prefill），本轮改动对 decode 因 `tiles ≤ 28` 天然隔离 | evidence: `examples/shared_expert_mlp_perf4/perf_opt/{opt_log.md,perf_records.jsonl}` |

**流程问题**：本任务的 `harness/capture.py` 以 `--tag` 命名输出目录，同一 tag 下重复 `--config`
采集会互相覆盖 summary（第一轮 3 个 t32 配置被覆盖，只剩最后一个）→ 建议 `capture.py` 在 tag 目录下
带 config 哈希子目录（本轮用不同 tag 规避，`r2-guns2` / `r2-dnns4` / `r2-guns2-dnns4`）。

（本节内容与 `.agents/platforms/toolchains/ascend/knowledge/` 的条目对应关系见 §12，
条目回写已就地完成，供终态 evolver 去重。）

---

## 12. pattern-library 回写（ED-C）

| 目标文件 | 动作 | 条目 |
|---|---|---|
| `knowledge/execution-patterns.md` | 新增 | `PL-950-persistent-gemm-tile-loop`（含 `repro: repro/PL-950-persistent-gemm-tile-loop.py`） |
| `knowledge/constants.md` | 追加「修正附录」 | `CONST-950-gemm-per-tile-floor`（原文保留，追加"可摊薄 45–100%"的更正与存活硬上限清单） |
| `knowledge/capability-gaps.md` | 新增 | `GAP-950-dualcopy-l0c-cast`（L0C→UB dual_copy 不支持类型转换） |
| `knowledge/repro/` | 新增 2 个 repro | `PL-950-persistent-gemm-tile-loop.py`、`TRAP-950-dualcopy-no-cast.py` |

---

## 13. 生产采纳与验收（production adoption）

### 13.1 备份 / 覆盖 / 哈希

| 项 | 路径 | sha256 |
|---|---|---|
| 备份（覆盖前，= 本轮 baseline） | `..._kernel/history_version/SharedExpertMLPFwdOp_pre_persistent.py` | `3c5df0fd883819fb59002c1a06029f0b24aa493d78e6dcd0db91f09819cfc5a8` |
| 覆盖后（生产 active source） | `..._kernel/perf_opt/SharedExpertMLPFwdOp.py` | **`547ff73b151d7336982122dc87410eb6fa56f21b435fbb460fcfe1c960e9d02e`** |
| 来源（本任务 final artifact） | `examples/shared_expert_mlp_perf4/perf_opt/SharedExpertMLPFwdOp.py` | `547ff73b…`（两者 byte-identical） |

集成包只改 `perf_opt/SharedExpertMLPFwdOp.py` 一个文件 + `history_version/` 一个备份；**未新增任何文件**，
未改 `op / manifest / test / bench / wrapper`。

### 13.2 签名与 wrapper 分派核对（`harness/adoption_check.py`）

```
wrapper kernel class : ...perf_opt.SharedExpertMLPFwdOp.SharedExpertMLPKernel
active file sha      : 547ff73b…  (= 任务目录 artifact)
sig __init__         : (self, num_tokens, hidden_size, ffn_size, dtype=torch.bfloat16, config=None, *, device_index=None)
sig forward          : (self, hidden, w_gate_up, w_down)
sig build_kernel     : (num_tokens, hidden_size, ffn_size, dtype_str, config=None)
PERSIST_CORES        : 28
op kernel map        : {'shared_expert_mlp': '...perf_opt.SharedExpertMLPFwdOp'}
  kimi-k2-t1     region=tiny     bm= 16 bn_gate=128 bn_down=256 gu_tiles= 144 persist_gu=True  dn_tiles=  28 persist_dn=False
  ds-v3-t32      region=decode   bm= 32 bn_gate=128 bn_down=256 gu_tiles=  16 persist_gu=False dn_tiles=  28 persist_dn=False
  glm45-t32      region=decode   bm= 32 bn_gate= 64 bn_down=256 gu_tiles=  24 persist_gu=False dn_tiles=  20 persist_dn=False
  kimi-k2-t512   region=prefill  bm=256 bn_gate=128 bn_down=256 gu_tiles= 288 persist_gu=True  dn_tiles=  56 persist_dn=True
  ds-v3-t4096    region=prefill  bm=256 bn_gate=128 bn_down=256 gu_tiles= 256 persist_gu=True  dn_tiles= 448 persist_dn=True
```

`default_config` 仍是 **property**，`pick_region` / `_region_defaults` 仍在工厂内按 M 解析（region 逐 shape
正确：tiny / decode / decode / prefill / prefill）；持久化只对 `tiles > 28` 且 `split_k == 1` 的 launch 生效
——decode 全系与所有 tail 形状的编译形态不变。

### 13.3 编译级隔离证明（`/tmp/opencode/compile_identity.py`）

对同一 shape 用覆盖前后的两个 artifact 各编译一次，比较生成的 kernel source 哈希：

| shape | 生成代码是否 byte-identical | 说明 |
|---|---|---|
| 1x7168x18432 | **identical**（down `34e7d322…`） | 未受影响 |
| 32x7168x2048 | **identical**（gate/up `c6e034dc…`、down `8318061a…`） | 未受影响 |
| 32x5120x1536 | **identical**（gate/up `c914812e…`、down `81bcf1db…`） | **未受影响**（gu 24 tile / dn 20 tile ≤ 28） |
| 512x7168x18432 | 改变（gate/up 5337→6849 B、down 2382→2773 B） | 持久化生效 |
| 4096x7168x2048 | 改变（gate/up 5335→6879 B、down 2378→2904 B） | 持久化生效 |

即：**只有 512 与 4096 的代码变了**，其余 3 个 case 的机器码逐字节相同 —— 它们之间的任何时延差异
只能是测量环境（见 §13.5 的 glm45 噪声带）。

### 13.4 回归

| 项 | 结果 |
|---|---|
| `pytest tests/ops/test_fused_moe_shared_expert.py -q`（cwd `examples/TileOPs`） | **25 passed, 14 warnings in 3.11s** |
| 报告内 correctness（同套用例） | 100.0% (25/25)，avg max abs error 1.97e-04 |
| 逐位一致性（A/B） | `max|Δ| = 0`（5 个 workload） |

### 13.5 单算子报告 × 2（生产路径）

命令（cwd `examples/TileOPs`，`TILEOPS_TASK_DIR=examples/shared_expert_mlp`）：

```
python -m tileops.reporting.cli run --op SharedExpertMLPFwdOp --prof-mode msprof
```

| 项 | run 1 | run 2 |
|---|---|---|
| run_id | `20261130_064808_265732_SharedExpertMLPFwdOp` | `20261130_065220_980157_SharedExpertMLPFwdOp` |
| status | **passed** | **passed** |
| `invalid_*` | 0（run.json 无 `invalid` 键） | 0 |
| correctness | 25/25 | 25/25 |
| 日志 | `logs/final/production_report_run1.log` | `logs/final/production_report_run2.log` |

逐 case（`t_op_us` = report 的 msprof 口径；MFU = report 判定值；MBU = `bytes/(t_op·1.6e12)`）：

| case | run1 T_op | run2 T_op | MFU (r2) | MBU (r2) | launch 分解 (run2) | 判定 |
|---|---:|---:|---:|---:|---|---|
| 4096×7168×2048 | 1056.451 | **1057.541** | **90.26%（report 90.3%）** | 14.13% | gate/up 703.418 + down 354.123 | **PASS（≥90%）** |
| 512×7168×18432 | 1135.017 | **1135.307** | **94.59%（report 94.6%）** | 45.49% | gate/up 769.056 + down 366.251 | **PASS（≥90%）** |
| 1×7168×18432 | 530.821 | **530.069** | 0.396%（带宽受限） | **93.48%** | gemm 526.684（两 launch）+ silu_mul 3.385 | 带宽 1.496 TB/s = 设备顶 |
| 32×7168×2048 bf16 | 63.830 | **64.654** | 11.54% | **86.29%** | gate/up 43.807 + down 20.847 | MBU 瓶颈见 §10.2 |
| 32×7168×2048 fp16 | 65.315 | **64.593** | 11.55% | **86.37%** | gate/up 43.788 + down 20.805 | 同上 |
| 32×5120×1536 | 40.088 | **38.266** | 10.44% | **78.46%** | gate/up 24.320 + down 13.946 | 代码未变，见噪声带 |

**本轮目标核对：4096 = 90.3–90.4% MFU、512 = 94.6% MFU → 两个计算受限 case 均 ≥90% ✓**

`report.md` 的 Acceptance 列为 `MFU 94.6% (2P/4F)`：2 个计算受限 case（4096、512）PASS，4 个访存受限
case 按 cube-MFU 判据 FAIL —— 与采纳前报告结构相同（这 4 个 case 的判据本身就是带宽上限
0.423% / 13.4%，实测分别达到 1.493–1.496 TB/s 与 1.363–1.394 TB/s）。

### 13.6 是否有回退（逐 case 对照采纳前生产报告）

| case | 采纳前生产报告（baseline，历史 3 次） | 采纳后（run1 / run2） | 结论 |
|---|---|---:|---|
| 4096×7168×2048 | 1116.813（20261126）/ 1107.166 / 1132.632 | 1056.451 / **1057.541** | **−5.3% vs 1116.8**，无回退 |
| 512×7168×18432 | 1176.064 / 1175.983 / 1203.313 | 1135.017 / **1135.307** | **−3.5%**，无回退 |
| 1×7168×18432 | 531.982 / 532.831 / 535.080 | 530.821 / **530.069** | −0.4%，无回退（代码未变） |
| 32×7168×2048 bf16 | 64.639 / 64.657 / 65.233 | 63.830 / **64.654** | 持平（代码未变） |
| 32×7168×2048 fp16 | 65.495 / 65.292 / 64.433 | 65.315 / **64.593** | 持平（代码未变） |
| 32×5120×1536 | **37.256 / 40.150 / 40.200** | 40.088 / **38.266** | **落在采纳前自身的 37.3–40.2 噪声带内**，且生成代码逐字节相同 ⇒ 非本改动导致 |

`glm45-t32` 在生产路径上是双态/噪声（同一 baseline 的三次报告分别 37.3 / 40.15 / 40.20，跨 7.9%），
隔离采集（每 case 独立进程）为 37.085（baseline）→ 36.629（采纳后），且编译产物 identical。

### 13.7 记录与清理

- `perf_records.jsonl` 追加 6 条 `phase=merged`（`round=3`、`candidate_id=r6-persist-merged`、
  `report_run_id=20261130_065220_980157_SharedExpertMLPFwdOp`、`msprof_raw_path=` 该 report 的
  `artifact_dir`）；既有 23 行未改动（append-only）。
- 历史报告对照数据来自 `examples/TileOPs/reports/tileops/{20261124_141934,20261125_103948,20261126_113212}_SharedExpertMLPFwdOp/run.json`。
- `/tmp/tileops_msprof_*` 已清理；单卡执行（`TILEOPS_950PR_CARDS=0`）。
- 回滚方式：`cp history_version/SharedExpertMLPFwdOp_pre_persistent.py perf_opt/SharedExpertMLPFwdOp.py`
  （恢复 sha `3c5df0fd…`）。

---

# SharedExpertMLPFwdOp — Stage 4 Round 5（2026-12-28，本地无锁频开发口径）

**基线 / round 4 交付件**：`_baseline_r0.py` sha256 `547ff73b151d7336982122dc87410eb6fa56f21b435fbb460fcfe1c960e9d02e`
（= 生产报告 `20261130_065220_980157_SharedExpertMLPFwdOp` 生效件）。
**本轮交付件**：`SharedExpertMLPFwdOp.py` sha256 `fd8f4bbdca11624038130aaf5dcb5360b2c4b615c3945bb4b70fa350e2957df5`
（= 候选 `cand_store_down.py`，相对基线**仅 2 行**：`_gemm_nt_program` 两个 `T.copy(c0, C...)` 加 `l2_cache_ctrl="WBH_FV"`）。
**框架侧任务目录**：`examples/shared_expert_mlp_perf5/perf_opt/`（`opt_log.md`、`SharedExpertMLPFwdOp.py`、`_baseline_r0.py`、`cand_*.py`、`results/`、`experiments/`、`perf_records.jsonl`）。

## R5.1 口径

- 工具：`msopprof` 单次算子调用 `Task Duration(us)`（`harness/capture.py`，每臂 `--repeats` 取每次 launch 中位；
  `T_op` = 所有 launch 中位之和）。**未使用** 生产 report / 锁频 `ascend950-profiler-locked-v1`（容器无站点 clock-config）。
- MFU = `(6TSH + 6TS) / (T_op · 378e12)`；MBU = `2(2TH + 3SH) / (T_op · 1.6e12)`（与 `perf/perf.json` 同式）。
- 汇总口径三义（必须写清）：
  1. 验收主指标 MFU（MANIFEST `perf.mfu`，主 case `kimi-k2-t512`）：基线 94.59%（本机 3 rep 94.55%）→ **94.65%**；
  2. compute 类 2 例（`kimi-k2-t512`、`ds-v3-t4096`）算术平均 MFU：92.77%（交替 A/B 92.654%）→ **93.131%**（≥90% 目标）；
  3. 全 6 例算术平均 MFU：36.63% → 36.76%；受 roofline 上限 ~40.1% 约束（4 个访存型 case 的 MFU 上限 0.42/13.41/13.41/13.35%），**不可能**到 90%。

## R5.2 复用团队经验与实测（必须真正复用后判定）

| 来源 | 经验 | 实测结果（T_op，µs） | 判定 |
|---|---|---|---|
| Hadamard / RoPE / MLAKVCacheWrite / PagedKVCacheWrite | 输出 store `WBH_FV(8)` | 仅 down C store：5/6 改善（见 R5.3）；gate/up `dual_copy` OUT 加 hint：t4096 1050.53（无收益）；全 store：与仅 down 同水平 | **采纳 down C store** |
| 同上 + FusedMoEExperts | 输入读 `NOTALLOC_KEEP(4)` | 权重 B/W 加：t512 1229.64（+8.3%）、t4096 1211.19（+15.4%）；激活 A 加：t512 1684.11、t4096 1176.89、t32-bf16 81.56、glm45 54.80（+12~48%） | **否决**（A/W 被多 tile 复用，不能关 L2 分配） |
| DeltaNetFwd / GQA / FP8LightningIndexer | `unit_flag_ctrl=3`（gemm+dual_copy/copy） | 采集失败：kernel 运行失败，device error **507014**，profiling 解析失败 | **否决**（多步累加 + 条件 clear_accum 不兼容） |
| 王艺华通用方法论 / perf4 历史 | tile/stage/bk 扫参、persistent round-robin grid、M-region dispatch、SFU epilogue | 基线已含全部结构项；本轮用 `--config` 实测 down_bk=256 / down_bn=192 / down_ns=2 / gu_bk=256 / gu_ns=2（2 rep）：无稳定收益（末次：ds-t32-bf16 67.53、glm45 36.96、t512 1136.92、t4096 1061.36） | **保持基线配置** |
| FusedMoEFwd / Mamba2 | 「输出写回 L2 提示绝不加（会慢 30%+）」 | 本算子相反：大输出（down C 7–59 MB）受益，glm45 小输出 +0.57%（噪声带内） | **按工作集区分** |

## R5.3 采纳件同会话交替 A/B（3 轮 × 2 rep，6 样本中位）

| workload | base (µs) | cand (µs) | Δ | base MFU/MBU | cand MFU/MBU |
|---|---:|---:|---:|---:|---:|
| kimi-k2-t1 | 531.32 | 530.99 | −0.06% | 0.39 / 93.25 | 0.40 / 93.31 |
| kimi-k2-t512 | 1136.46 | 1134.61 | −0.16% | 94.49 / 44.40 | **94.65** / 44.48 |
| ds-v3-t32-bf16 | 65.25 | 64.80 | −0.69% | 11.43 / 85.24 | 11.51 / 85.83 |
| ds-v3-t32-fp16 | 65.15 | 65.04 | −0.18% | 11.45 / 85.37 | 11.47 / 85.52 |
| ds-v3-t4096 | 1051.13 | 1041.95 | −0.87% | 90.81 / 12.22 | **91.61** / 12.33 |
| glm45-t32 | 36.41 | 36.62 | +0.57% | 10.97 / 82.11 | 10.91 / 81.65 |

汇总（交替 A/B 中位）：compute 2 例平均 MFU **92.654 → 93.131%**；主 case MFU **94.495 → 94.648%**；
全 6 例平均 MFU 36.592 → 36.757%；全 6 例平均 MBU 67.101 → 67.187%。

**3 rep 独立会话对照**（`results/summaries/base` vs `cand_store_down_t3`）：
t512 1135.74→1134.31、t32-bf16 65.80→64.62、t4096 1049.18→1041.53、glm45 36.39→37.18；
另测 fp16 64.71→64.05、kimi-t1 532.16→530.84。与交替 A/B 同向，仅小幅漂移（±0.3%）。

**5 rep 专项（glm45）**：base 36.631 vs cand 37.043（+1.1%）；glm45 在历史生产报告中自身噪声带 37.3–40.2 µs，
按主目标收益接受该小幅回退。

## R5.4 编译产物核对与精度

- 生成码：down GEMM 的 fixpipe store 由默认 `asc_store_l2_cache_mode>(4)` 变为 `asc_store_l2_cache_mode>(8)`（`WBH_FV`）。
- 精度：`cand_store_down.py --level all` → L0 13/13、L1 7/7、L2 3/3、boundary 11/11 全过，`[PRECISION_PASS]`，
  `max_abs_diff=2.000e+00`（bf16/fp16 容差内）；未改数值路径（fp32 累加 + 边界一次舍入）。
- 证据：`perf/local_20261228/round5_store_down_ab.json`、`perf/perf_records.jsonl`（round 5，`r7-l2-store-merged`，
  追加 6 行）、框架侧 `examples/shared_expert_mlp_perf5/perf_opt/results/`。

## R5.5 回滚与限制

- 回滚：用 `547ff73b…`（`_baseline_r0.py` / `kernel/history_version/SharedExpertMLPFwdOp_pre_l2_store.py`）
  恢复 `SharedExpertMLPFwdOp.py`；**不要**动 `kernel/moe/shared_expert_mlp/shared_expert_mlp.py` 等其它快照。
- 限制：本轮为本地无锁频开发口径；`perf.json` / `MANIFEST.yaml` / 验收报告 §1–§5 的 2026-11-30 正式判定保留未覆盖，
  待 `ascend950-profiler-locked-v1` 环境复测回填。

---

# SharedExpertMLPFwdOp — Stage 4 Round 6（2026-12-28，MBU 专项，本地无锁频开发口径）

**基线 / round 5 交付件**：`_baseline_r5.py` sha256 `fd8f4bbdca11624038130aaf5dcb5360b2c4b615c3945bb4b70fa350e2957df5`。
**本轮交付件**：`SharedExpertMLPFwdOp.py` sha256 `44625cdd74d14e09a01892d3ce521828f6e56a7658ba0b8c619de4f58ba8db39`
（= `cand_mbu.py`，相对 round 5 仅新增 `_decode_down_bn` 与 decode 区 `cfg["down_bn"] = _decode_down_bn(hidden_size)`）。
**框架侧任务目录**：`examples/shared_expert_mlp_perf6/perf_opt/`（`opt_log.md`、`SharedExpertMLPFwdOp.py`、`_baseline_r5.py`、`cand_*.py`、`results/`、`experiments/`、`perf_records.jsonl`）。

## R6.1 目标与口径

- 目标 case：4 个 MBU 受限小 M 用例（decode/tiny）：`kimi-k2-t1` 93.31%、`ds-v3-t32-bf16` 85.83%、
  `ds-v3-t32-fp16` 85.52%、`glm45-t32` 81.65%（round5 后）。
- 工具：`msopprof` 单次算子调用 `Task Duration(us)`，每 launch 取中位，`T_op` = 所有 launch 中位之和；
  MBU = `2(2TH + 3SH)/(T_op · 1.6e12)`。同会话交替 A/B。

## R6.2 候选实测

| 候选 | 实测 | 判定 |
|---|---|---|
| `cand_wload_dec.py`：仅 `mt==1`（decode/tiny）给权重 B/W 读加 `NOTALLOC_KEEP`（prefill 不动） | 交替 A/B 3×2 rep 中位：t32-bf16 65.50→64.64（−1.32%）但 fp16 64.63→64.77（+0.23%）、glm45 36.73→36.76（+0.09%）、t1 531.94→531.95（0.00%）；不一致 | 否决 |
| `down_ns=2`（decode down 流水深度） | t32-bf16 64.27→65.23（+1.5% 回退）、fp16 65.04→64.94（−0.15%） | 否决 |
| `down_bn=192`（glm45 decode down：20→27 blocks，一波填满 28 核） | 交替 A/B 3×2 rep：glm45 36.873→36.2225（−1.76%），down kernel 13.30→12.80 µs | **采纳（规则化）** |
| `down_bk=256` / `+down_ns=2` / `down_bn=192+down_bk=256`（glm45） | 36.87 / 36.85 / 37.55 vs base ~36.7（无收益或变差） | 否决 |
| `block_k=256` / `gu_bk=256+down_bk=256`（kimi-t1） | 531.87 / 534.01 vs ~531.9（无收益） | 否决 |

## R6.3 采纳改动（规则化）

`_decode_down_bn(hidden_size)`：decode 区 down GEMM（`mt=1`，`w_down` 只读一次）选「保持 `ceil(n/bn) <= 28` 的最小 16 倍数 N tile」：
`bn = min(ceil16(ceil(n/28)), TUNED_BLOCK_N)`。
- 命中 manifest：`glm45-t32`（hidden=5120）`block_n 256→192`，blocks `20→27`；
  `ds-v3-t32`（hidden=7168）仍 256（28 blocks 不变）；prefill/tiny 完全不变。

## R6.4 复核（同会话交替 A/B，`base_r5` vs `cand_mbu`，3×2 rep 中位）

| workload | base_r5 (µs) | cand_mbu (µs) | Δ | base MBU/MFU | cand MBU/MFU |
|---|---:|---:|---:|---:|---:|
| glm45-t32 | 37.106 | 36.374 | **−1.97%** | 80.58% / 10.77% | **82.20%** / 10.98% |

其余 case 配置与 round5 等价（生成程序一致），单对测量：t32-bf16 64.465→64.999、t32-fp16 64.880→64.928、
t1 532.253→530.598、t4096 1042.414→1041.860（均在噪声内）。

**最终 6 例快照**（`round6_final` 3 rep；glm45 取交替 A/B 候选中位 36.374）：
t1 531.323（MBU 93.25%）/ t512 1135.010（MFU 94.62%）/ t32-bf16 65.015（MBU 85.56%）/
t32-fp16 65.250（MBU 85.25%）/ t4096 1041.563（MFU 91.65%）/ glm45 36.374（MBU 82.20%）。
汇总：MBU 受限 4 例平均 **86.564%**；compute 2 例平均 MFU **93.131%**；主 case MFU **94.615%**；
全 6 例算术平均 MFU 36.757%、MBU 67.175%。

**精度**：`cand_mbu.py --level all` → L0/L1/L2/boundary 全过，`[PRECISION_PASS]`。

## R6.5 回滚与限制

- 回滚：用 `fd8f4bbd…`（`_baseline_r5.py` / `kernel/history_version/SharedExpertMLPFwdOp_pre_decode_downbn.py`）
  恢复 `SharedExpertMLPFwdOp.py`。
- 限制：本地无锁频口径；`perf.json` / `MANIFEST.yaml` 冻结未覆盖；t32/kimi-t1 已近设备 HBM 屋顶，glm45 仍受双 launch 下限约束。

---

# SharedExpertMLPFwdOp — Stage 4 Round 7（2026-12-28，tiny gate/up 尾波对齐，本地无锁频开发口径）

**基线 / round 6 交付件**：`_baseline_r6.py` sha256 `44625cdd…`；**本轮交付件**：`SharedExpertMLPFwdOp.py` sha256
`278fbf486ac31f325e045dbc44dfc1f917713c3c0e0d2494ad8bbc160da54bbc`（= `cand_k1.py`）。
**框架侧任务目录**：`examples/shared_expert_mlp_perf7/perf_opt/`。

## R7.1 诊断

- tiny 区（M≤4）gate/up 走非融合 `gemm_nt`（m=1 不满足 fused epilogue exact-M 前置），`block_m` 夹 16；
  `w_gate_up` N=2S=36864，默认 `block_n=256` → tiles=`36864/256=144=5×28+4`；
  persistent grid=28：4 个 block 多跑第 6 个 tile，24 核空等。实测尾波代价约 **14 µs**（不是 26 µs）。

## R7.2 采纳改动（规则化）

`_region_defaults` tiny 区新增 `_tiny_gu_bn(2*ffn_size)`（16 倍数 `bn∈[256,1008]`，L1 在 bk=128/ns=2 下不超 512 KiB，
按 `tiles / (ceil(tiles/28)*28)` 最大选 bn）并设 `gu_ns=2`；kimi-k2-t1 → `block_n=448`（83 tiles=2×28+27），
其它区域/用例配置不变。

## R7.3 实测（同会话交替 A/B，3 轮×2 rep 中位，`cand_mbu` vs `cand_k1`）

| 项 | base (round6) | cand_k1 | Δ |
|---|---:|---:|---:|
| kimi-k2-t1 T_op (µs) | 531.655 | **520.229** | **−2.15%** |
| kimi-k2-t1 MBU | 93.194% | **95.241%** | +2.05 pt |

样本：base `[530.04, 530.48, 531.32, 531.99, 532.28, 532.57]`；cand `[518.77, 519.52, 519.66, 520.80, 520.98, 522.96]`。
护栏：`ds-v3-t32-bf16` 64.581、`glm45-t32` 36.595、`ds-v3-t4096` 1040.796（均配置未变/噪声内）。
**精度**：`cand_k1.py --level all` 全过 `[PRECISION_PASS]`。
顺带补测 glm45 `down_bk=384/512`（±`down_ns=2`）：36.65/36.95/37.03 vs 36.70 基线，无收益否决。

**round7 快照汇总**（kimi-t1 取交替 A/B 候选中位；其余 5 例沿用 round6 快照）：全 6 例算术平均 MFU 36.758% /
MBU **67.507%**；MBU 受限 4 例平均 **87.062%**；compute 2 例平均 MFU 93.131%；主 case MFU 94.615%。

## R7.4 回滚与限制

- 回滚：用 `44625cdd…`（`_baseline_r6.py` / `kernel/history_version/SharedExpertMLPFwdOp_pre_tiny_gu.py`）恢复 `SharedExpertMLPFwdOp.py`。
- 限制：本地无锁频口径；kimi-t1 剩余 ~16 µs 主要来自 `silu_mul` launch（~3.5 µs）与 3 阶段流水填充；M=1 融合未做。

---

# SharedExpertMLPFwdOp — Stage 4 Round 8（2026-12-28，decode gate/up 16 倍数掩码尾块 N-tile，本地无锁频开发口径）

**基线 / round 7 交付件**：`278fbf48…`；**本轮交付件**：`SharedExpertMLPFwdOp.py` sha256
`430e39c6720ae645b18aeead5292ace9485cb7e77ff525245a8706fc8e46f092`（= `cand_k2.py`）。
**框架侧任务目录**：`examples/shared_expert_mlp_perf8/perf_opt/`。

## R8.1 诊断

- `ds-v3-t32`（ffn=2048）decode gate/up 融合路径：`_one_wave_bn` 只能搜 64 的倍数，64→32 tiles（2 波慢 24%）、
  128→16 tiles，只开 16/28 核；gate/up 1.35 TB/s，被核数（~85 GB/s/核）限制。
- 非 64 倍数此前被 epilogue `block_n % VL == 0` / 无 tail mask 阻断；`ffn=2048` 无 64 倍数因子能在 `ceil(2048/bn)≤28` 内填满。

## R8.2 采纳改动

1. `_decode_gu_bn(n)`：decode 区 gate/up 每累加器 N tile 从 16 倍数 `[64..128]` 取最小满足 `ceil(ffn/bn)≤28` 的值；
   `ffn=2048` → **80**（26 blocks），`ffn=1536`（glm45）→ 64（24 blocks，原行为）；decode 区设 `gu_bn=2*bn`、`gu_tail_ok=True`，
   并由 `_decode_bk` 得 `gu_bk=512, gu_ns=2`（L1=192×512×2×2=393,216 B）。
2. 新增 `_gemm_nt_gate_up_tail_program`（仅 `block_n % VL != 0` 或 `s % block_n != 0` 时用，exact 路径不变）：
   `an=min(block_n, s-n0)` 裁剪 L1 权重 copy；UB 按 `n_pad=ceil(block_n/VL)*VL=128` 分配并用静态切片 `dual_copy(cg, cv_g[:, :block_n])`；
   SimdVF epilogue 用 `update_mask(lanes, 32)` 掩码尾 chunk；写回用 `if bx == nt-1` 静态分支，保持 `dual_copy` region 静态。
3. `_decompose` 仅在 `gu_tail_ok` 且首选候选合法（16 倍数、m/k exact、`ceil(ffn/cand0)≤28`、非 exact N）时走 tail 路径；否则原逻辑。

## R8.3 实测

- 配置筛查（t32-bf16，2 rep）：默认 `bn=80/bk=512/ns=2` **62.78 µs** 最佳；`bn=96`（专家方案，22 blocks）64.11 更慢；
  `bk=256` 63.20、`bk=256/ns=3` 63.17、`bk=128/ns=3` 63.80、`bn=112` 64.78，均变差。
- 交替 A/B（3 轮×2 rep，6 样本中位，`cand_k1` vs `cand_k2`）：

| workload | base (round7) | cand_k2 | Δ | base MBU/MFU | cand MBU/MFU |
|---|---:|---:|---:|---:|---:|
| ds-v3-t32-bf16 | 64.929 | **63.480** | **−2.23%** | 85.668% / 11.486% | **87.624%** / 11.748% |
| ds-v3-t32-fp16 | 64.770 | **62.961** | **−2.79%** | 85.879% / 11.514% | **88.346%** / 11.845% |

- 护栏：glm45 36.554、kimi-t1 521.228、ds-v3-t4096 1041.000（配置不变/噪声内）。
- 精度：`cand_k2.py --level all` → `[PRECISION_PASS]`（18.7 s）。

**round8 快照汇总**：全 6 例算术平均 MFU 36.874% / MBU **68.368%**；MBU 受限 4 例平均 **88.354%**
（t1 95.241 / t32-bf16 87.624 / t32-fp16 88.346 / glm45 82.204）；compute 2 例平均 MFU 93.131%；主 case 94.615%。

## R8.4 未到专家 91–93% 的原因

- 26 核 × ~54 GB/s = 1.41 TB/s，与实测 gate_up 59.3MB/42.0µs=1.41 TB/s 吻合；90% MBU 需总时 ≤61.8 µs，
  当前 62.96–63.48 µs，差 1.2–1.7 µs。
- `ffn=2048` 下 16 倍数均匀切分最多 26 块（bn=80）；bn=96 仅 22 块（实测更慢），bn=64 为 32 块两波（历史慢 24%）；
  28 块需非均匀宽度（如 24×80 + 4×32）的混合 epilogue，留作下一轮候选。Mega-Kernel 仍被全局跨核屏障缺失阻断。

## R8.5 回滚与限制

- 回滚：`278fbf48…`（`_baseline_r7.py` / `kernel/history_version/SharedExpertMLPFwdOp_pre_decode_gu_tail.py`）。
- 限制：本地无锁频口径；冻结 `perf.json`/`MANIFEST.yaml` 未覆盖；非均匀 28 块、M=1 融合 `silu_mul` 未做。

---

# SharedExpertMLPFwdOp — Stage 4 Round 9（2026-12-28，90% MBU 冲刺摸底；**无采纳，交付件保持 round 8 `430e39c6…`**）

**框架侧任务目录**：`examples/shared_expert_mlp_perf9/perf_opt/`；证据 `perf/local_20261228/round9_probe.json`。

## R9.1 mode=0 全局跨核屏障（探核弹）— ✅ AIV-only 可用

- TileLang `ascend_cross_core_set_flag(0, "PIPE_MTE3", 14)` / `wait_flag(0, "PIPE_S", 14)` 编为
  `asc_sync_inter_arrive/wait` → CANN `ffts_cross_core_sync(mode=0x00)` + `wait_flag_dev(14)`；
  CANN `dav_3510` 的 `SyncAllImpl` AIV-only 路径正是该原语（flag 14=`SYNC_AIV_ONLY_ALL`）。
- 最小测试：编译 OK；4 blocks 写→屏障→读邻块 20 轮全部正确 → **`MODE0_BARRIER_PASS`**。
- MIX（AIC+AIV）全局屏障为两级（intra-block flag 12/13 + AIC 间 mode0 flag 11，再由 AIC 唤醒 AIV），
  可作后续 mega-kernel 基础；本轮未实现混合 mega-kernel。

## R9.2 双宽度 28 块 gate_up（cand_k3，t32 `16×80+12×64`、glm45 `12×64+16×48`）— ❌ 变慢否决

- 已实现（动态宽度 `if_then_else` + `an` 裁剪 + 掩码 epilogue + 静态宽度写回），精度 `--level all` 全过。
- 实测：t32-bf16 63.480→**68.035**（gate_up 46.036）、t32-fp16 62.961→**66.210**、glm45 36.374→**38.159**。
- 原因：并行 makespan=最长块时间；`16×80` 仍有 width-80 关键路径（与 26×80 相同单块字节），
  新增 width-64 块提前空闲 + 动态宽度开销 → 更慢。均匀 26×80 已是 16 倍数约束最优。

## R9.3 配置筛查（`--config`，2 rep）— ❌ 全部无收益

- kimi-t1：`down_ns=2` 520.39、`down_bk=256/ns2` 520.72、`down_bn=128(+bk512/ns2)` 522–525，base 520.47 → 无收益/变差。
- ds-v3-t32-bf16：base 63.85；`down_bn=128/bk512/ns2` 65.41、`/bk256/ns3` 63.58、`/bk512/ns3` 67.27、`down_ns=2` 63.52、
  `gu_bk=448` 64.54 → 噪声内或无收益。
- glm45：`down_ns=2` 36.73 vs 36.37 → 无收益。

## R9.4 权重 `NOTALLOC_KEEP`（cand_wload2，仅 mt==1）— ❌ 噪声内不采纳

交替 A/B（3×2 rep 中位）：glm45 36.304→36.175（−0.36%）、t32-bf16 62.906→62.854（−0.08%）、
t32-fp16 62.814→62.511（−0.48%），均样本重叠/边缘噪声；与 round6 结论一致，否决。

## R9.5 M=1 融合 `silu_mul`（kimi-t1）— 仅分析未实现

- 方案：内部 `act` pad 到 16 行 + down 以 m=16 运行 + 返回 `out[:1]`，可复用融合 gate_up（需 M-tail 变体），
  省 `silu_mul` ~3.7 µs → kimi-t1 ~516.5 µs（MBU ~95.9%）；4 例均值仅 +0.2pt，未实现。

## R9.6 结论

本轮无采纳；交付件仍 `430e39c6…`，MBU 受限 4 例平均 **88.354%**（t1 95.241 / t32-bf16 87.624 / t32-fp16 88.346 /
glm45 82.204），全 6 例算术平均 MFU 36.874% / MBU 68.368%。主缺口在 glm45/t32 的短 kernel
（~1.41 TB/s 实测上限）与双 launch/ramp，仅靠 tile/config/权重提示无解；下一步需 MIX mega-kernel（mode0 屏障已验证可用）。

---

# SharedExpertMLPFwdOp — Stage 4 Round 10（2026-12-28，MIX Mega-Kernel 与 M=1 融合实测；**无采纳，交付件保持 `430e39c6…`**）

**框架侧任务目录**：`examples/shared_expert_mlp_perf10/perf_opt/`；证据 `perf/local_20261228/round10_mega_probe.json`。

## R10.1 工具链

- 本地 patched TileLang `tilelang-built-install`（ScopedMixExtractCube/Stitch）可用，probe A/B 均通过；
  **stock `venv-ascend950` 的 tilelang 0.1.15 无此 pass**，mega 路径依赖非标准构建，不能直接作为交付件。

## R10.2 glm45-t32 MIX Mega-Kernel（cand_mega.py）— 正确但仅 −2.1%

- 结构：`T.Kernel(28)` + `T.Cube`（Phase1 bid<24 gate/up 双 L0C → RAW fixpipe；mode2 等 AIV；Phase2 bid<27
  down GEMM → OUT WBH_FV）+ `T.Vector`（gate/up 门控写 ACT；`mode0` AIV 全核屏障 flag14；mode2 通知 AIC）。
- 校验：`--level all` `[PRECISION_PASS]`（105 s）；20 轮随机压力通过。
- 同会话交替 A/B（2 轮×2 rep 中位）：base 36.807 µs（81.236% MBU）→ cand **36.040 µs**（**82.966% MBU**），
  **−2.09%（−0.77 µs）**；样本 base `[36.13,36.51,37.11,37.11]` / cand `[35.68,35.91,36.17,36.42]`。
- 为何远小于预测 3 µs：T_op 是各 kernel Task Duration 之和（不含 launch 间空隙）；mega 省掉的仅是第二 kernel
  prologue（<1 µs），两阶段仍各自 cold-start 流水线，RAW 写/读 + 门控 Vector + 屏障抵消剩余收益。
- 决策：不采纳（收益小 + patched 工具链依赖）。

## R10.3 ds-v3-t32 Mega — ❌ 全部更慢

L1 组合超限（阶段1 393,216 + 阶段2 ns3 221,184 = 614,400 > 524,288）被迫降 stage/bk：
mega 默认（ns2=1）bf16 **67.979** / fp16 **69.523**；`gu_ns=1`（ns1=1,ns2=3）**64.267**；
`gu_bk=256`（ns1=2,ns2=3）**63.718** — 均慢于 round8 的 63.480 / 62.961。

## R10.4 kimi-t1 M=1 融合 silu_mul（cand_m1.py）— ❌ +19.1% 变慢

内部 act pad 16 行 + 融合 gate/up（bn=224,bk=256,ns=2, nt=83 persistent）+ down m=16 + `out[:1]`；
stock tilelang 可编译运行，但 T_op **619.805 µs**（gate_up_m1 444.104 + down 175.701）vs round8 **520.229 µs**：
83 个 tile × 每 tile 融合 epilogue `dual_copy`+SimdVF 约 1.2 µs ≈100 µs，远超省下的 silu_mul 3.7 µs。

## R10.5 结论

本轮无采纳；交付件仍 `430e39c6…`，MBU 受限 4 例平均 **88.354%** 不变。三条认知：
1) mega 不会自动提速：T_op 不含 launch gap，只有把阶段2 的流水启动与阶段1 重叠才有收益，但 gate_up 已打满 HBM；
2) M=1 融合只适合 tile 数少的形状，大 N（83 tile）每-tile epilogue 远贵于独立 silu_mul（3.7 µs）；
3) ScopedMix 需要正式合入编译器后才可能用于交付。

---

# SharedExpertMLPFwdOp — Stage 4 Round 11（2026-12-28，PMU + 三档消融 + `silu_mul` 单波修复；**采纳 silu 修复**）

**基线 / round 10 交付件**：`430e39c6…`；**本轮交付件**：`SharedExpertMLPFwdOp.py` sha256
`11d5443d55a622348cf51be69758192b27ac2110ad35ccf0d77b45224ba4f7c6`（= `cand_silu.py`）。
**框架侧任务目录**：`examples/shared_expert_mlp_perf11/perf_opt/`。

## R11.1 PMU（raw PipeUtilization 均值/max）

- ds-v3-t32-bf16 gate_up（26 块）：`aic_mte2_ratio 0.962/.974`、mte2_active_bw 66.4 GB/s、cube 0.138、mte1 0.238、
  scalar 0.027、aiv_vec 0.003、aiv_mte3 0.007 → MTE2 96% 忙，仅 3.8% 空闲（~1.6 µs fill/drain）。
- ds-v3-t32-bf16 down（28 块）：`mte2 0.944/.955`、mte2bw 58–62 GB/s、fixpipe 0.014、scalar 0.036 → ~1.2 µs 空闲。
- glm45-t32 gate_up（24 块）：`mte2 0.934–0.940`、mte2bw 74–75 GB/s、cube 0.143、aiv_vec 0.004 → ~1.4 µs 空闲。
- glm45-t32 down（27 块）：`mte2 0.909–0.919`、mte2bw 60–61 GB/s、scalar 0.057–0.08、fixpipe 0.024 → ~1.2 µs 空闲。
→ 全部 kernel 为 MTE2 瓶颈，实测 MTE2-active 有效带宽 ≈ **1.45 TB/s**；epilogue 占比 0.3–0.4%。

## R11.2 三档剥离消融（同会话 2 rep，gate_up）

| 档 | t32-bf16 (µs) | glm45 (µs) | 说明 |
|---|---:|---:|---|
| ① 纯拷贝（无 gemm） | 50.164 | 33.296 | **无效档**（无 MTE1 consumer 时同步退化、比 full 还慢），不能当 HBM 屋顶 |
| ② GEMM + fixpipe RAW（去 epilogue） | 42.084 | 23.111 | 有效无-epilogue 对照 |
| ③ 生产 full（dual_copy+SimdVF+ACT） | 41.960 | 23.718 | 与②差值 = epilogue 暴露 |

- t32：full 41.960 vs 42.084 → **epilogue 暴露≈0**（完全被流水掩盖）；瓶颈是 MTE2 96% 忙 × 1.45 TB/s + fill/drain。
- glm45：full 23.718 vs 23.111 → **epilogue 暴露≈0.61 µs（2.6%）**。

## R11.3 `kimi-k2-t1` stock 小测

1. `_build_silu_mul` 单波规则（**采纳**）：原 bn=256 → 72 blocks 在 56 AIV 上跑 2 波（56+16）；
   新规则取最小 VL 倍数使 `mt*ceil(N/bn)≤VECTOR_CORES` 且 UB 允许 → kimi-t1 **bn=384，48 blocks 单波**。
   - silu kernel：3.72→**2.91 µs**（−22%，−0.81 µs）；
   - 交替 A/B（3 轮×2 rep 中位）：518.883→**517.618 µs**（−0.24%）；样本 base `[518.42,518.67,518.87,518.90,520.51,521.77]` / cand `[516.70,517.57,517.57,517.67,517.87,519.67]`；
   - MBU 95.488→**95.721%**；精度 `--level all` `[PRECISION_PASS]`（29.1 s）。
2. `down_bk=384, down_ns=2`（否决）：520.826 vs 519.909（down 177.12 vs 176.05）→ 更慢。

**round11 快照汇总**：全 6 例算术平均 MFU 36.874% / MBU **68.448%**；MBU 受限 4 例平均 **88.474%**
（t1 95.721 / t32-bf16 87.624 / t32-fp16 88.346 / glm45 82.204）；compute 2 例平均 MFU 93.131%；主 case 94.615%。

## R11.4 ScopedMix 策略

- 按当前 stock `venv-ascend950` 交付口径，**不把本地 patched `tilelang-built-install` 作为交付依赖**；
  路线 1（Mega 2-Half 流水/L1 复用/去 RAW）需先把补丁合入正式工具链再评估。
- stock 路线结论：t32/glm45 剩余差距 = MTE2 有效带宽 1.45 TB/s + 3–8% fill/drain，epilogue 不是瓶颈；
  要继续破 90% 只能靠跨 kernel 合并/重叠（需补丁）或改数值路径。

## R11.5 回滚与限制

- 回滚：`430e39c6…`（`_baseline_r10.py` / `kernel/history_version/SharedExpertMLPFwdOp_pre_silu_bn.py`）。
- 限制：本地无锁频口径；冻结 `perf.json`/`MANIFEST.yaml` 未覆盖。

---

# SharedExpertMLPFwdOp — Stage 4 Round 12（2026-12-28，Stock 自动 Mix 探针 / Memory PMU / 配置小测；**无采纳**）

**框架侧任务目录**：`examples/shared_expert_mlp_perf12/perf_opt/`；证据 `perf/local_20261228/round12_stock_mix_probe.json`。

## R12.1 Stock 自动 Mix 单 Launch 探针

- stock tilelang 0.1.15（无 ScopedMix）可把 Phase1(gate_up+dual_copy→ACT) + Phase2(down) 编成单 `__mix__(1,2)`，
  编译器自动插本地 intra 同步（AIC `intra_wait(MTE2,16/0)` 等在 AIV 写 ACT 之后）。
- 但跨块全局屏障无法安全表达（生成码证据）：
  ① AIC-only mode0 屏障 `set/wait(0,"PIPE_FIX",15)` 编译后排在 `intra_wait(16/0)` **之前**（行48-49 vs 50-51），
     AIC 在本地 AIV 写完 ACT 前就过全局屏障 → Phase2 跨块读 ACT 竞态；
  ② AIV→AIC 手工 flag：`set(2,"PIPE_MTE3",15)+wait(2,"PIPE_M",15)` → assign_core Fatal（flag 同时落 Vector/Cube）；
  ③ `wait(2,"PIPE_MTE2",15)` 能编但 wait/arrive 都落在 AIV（line80 wait 早于 line88 arrive）→ 无效；
  ④ 屏障用 `PIPE_MTE2` → Fatal ambiguous；dummy ACT copy 依赖被调度到 Phase2 循环后，屏障顺序不变。
- 结论：stock 自动 Mix 能编单 launch，但无合法全局屏障落点，**未作可用路径/未测性能**；路线 1 仍需编译器支持。

## R12.2 Memory PMU（逐字节对账）

- glm45 gate_up read_main 39.32MB = 权重 31.46 + A×24 7.86（A 占 **20.0%**）；down 18.38MB = 15.73 + ACT×27 2.65（14.4%）。
- t32-bf16 gate_up 70.65MB = 58.72 + A×26 11.93（**16.9%**）；down 33.03MB = 29.36 + ACT×28 3.67（11.1%）。
- kimi-t1 gate_up 529.6MB ≈ 权重 528.5 + A×28 ≈0.4（~0.1%）。
- 结论：decode 实际 MTE2 读流量比声明字节多 11–20%（每块重读 A/ACT），叠加上双 kernel 1.2–1.6µs fill/drain，
  解释了声明 MBU 上限；`read_main` 与 `GM_to_L1` 相等，属 MTE2 管道搬运字节（不区分 L2 命中/HBM 实读）。

## R12.3 配置小测（均否决）

- glm45 `gu_bk=320, gu_ns=3`：37.398 vs 37.312 → 无收益。
- glm45 `down_ns=4`：交替 A/B 3×2 rep：base 36.181 → cand **36.667（+1.34% 更慢）**；单轮看似快 0.63µs 是噪声。
- ds-v3-t32-bf16 `down_ns=4`：64.112 vs 64.225（session）/63.480（round8）→ 否决。

## R12.4 结论

- 本轮无采纳；交付件保持 `11d5443d…`，MBU 4 例均值 **88.474%** 不变。
- Decode 声明-MBU 的剩余缺口 = 实际 MTE2 流量多 11–20% + 双 kernel fill/drain；无免费参数空间。

---

# SharedExpertMLPFwdOp — Stage 4 Round 13（2026-12-28，配置筛查 + Stock 小改候选；**全部否决，无采纳**）

**框架侧任务目录**：`examples/shared_expert_mlp_perf13/perf_opt/`；证据 `perf/local_20261228/round13_probe.json`。

## R13.1 Stock 自动 Mix 探针（作用域拆分仍失败）

- `set(2,"PIPE_MTE3",15)` 放在 `if bid>=0` 作用域、`wait(2,"PIPE_M",15)` 放在 Phase2 `if bid<27` 作用域 → assign_core 仍 Fatal
  （flag15 同时落 Vector/Cube），stock 自动 Mix 全局屏障无法表达（Round 12 结论不变）。

## R13.2 L2Cache PMU

- aic_read 命中率均值：glm45 gate_up 18.8%（raw 31.8%）、glm45 down 13.8%（20.6%）、t32-bf16 gate_up 15.8%（27.6%）、
  t32-bf16 down 10.7%（16.8%）、kimi-t1 gate_up 0.2%（0.4%）→ A/ACT **不是 100% L2 命中**，重复读有真实 miss，
  与 Round 12 的 +11–20% MTE2 实读流量一致。

## R13.3 配置筛查（2 rep）

- glm45：base 36.912；`down_bk=192/ns3` 37.072、`ns4` 37.140、`down_bk=256/ns4` 36.931 → 无收益。
- t32-bf16：base 63.010；`gu_bk=256/ns4` 62.910、`down_bk=256/ns3` 63.743、`down_bk=128/ns4` 62.708、`ns5` 62.869、
  `ns6` 62.988 → 噪声带/更慢，保守否决。
- kimi-t1：base 519.513；`down_bk=256/ns3` 521.114、`down_bk=128/ns4` 518.617、`ns5` 520.549、`ns6` 518.888、
  `gu_bk=256/ns2` 520.031 → 噪声带/更慢。

## R13.4 候选小改

- `cand_silupipe`（tpb==1 去双缓冲）：kimi-t1 silu 3.075 vs 2.870，T 519.754 vs 518.748 → 更慢，否决。
- `cand_static`（gemm_nt + gate_up_tail 静态宽度分支）：t32-bf16 63.511 vs 63.060，gate_up_tail 42.666 vs 41.722（+0.94µs）→ 否决。
- `cand_static_down`（仅 gemm_nt 静态宽度）：glm45 A/B 3×2 rep base 36.467 → 36.349（−0.32% 噪声；down 12.758→12.742）→ 否决。
- `cand_unroll`（gate_up epilogue 16 行展开）：A/B 36.467 → 36.673（+0.57%）→ 否决。
- `cand_nohint`（decode 关 WBH_FV）：glm45 A/B 36.467 → 36.236（−0.63%，但 down 12.758→12.824 变慢，差值来自噪声）；t32 63.499 vs 63.060 → 否决。

## R13.5 结论

- 本轮无采纳；交付件保持 `11d5443d…`，MBU 4 例均值 **88.474%** 不变；全 6 例算均 MFU 36.874% / MBU 68.448%。
- 未做：compute 2 例 S 维拆尾波（纯 stock，提升 MFU 不影响 4 例 MBU 均值）。



