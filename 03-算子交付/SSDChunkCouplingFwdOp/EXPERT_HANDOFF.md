# SSDChunkCouplingFwdOp — 调优交底与专家会诊文档

> 整理日期：2026-12-16 ｜ 负责人：lvpanhao ｜ 目标平台：Ascend 950PR（`ascend-950pr-9579`，28 Cube / 56 Vector，128 GiB HBM）
> 用途：把本算子的语义、契约、当前实现、七轮调优的全部实测证据、已采纳/已否决路线、以及尚未解决的问题整理给专家，重点请专家判断“下一刀”往哪里切。
> 当前生效实现：`examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`（sha256 `183d65c8…`）
> 设计文档：`examples/ssd_chunk_coupling/_ssd_chunk_coupling_kernel/DESIGN.md` ｜ 生产报告：`examples/TileOPs/reports/tileops/20261203_052906_725766_SSDChunkCouplingFwdOp/`

---

## 0. 一页摘要（先给专家看结论）

- **算子**：Mamba-2 / SSD 的 `tril(C @ Bᵀ)`，每个 `(batch, chunk, group)` 独立算一个 `chunk_len × chunk_len` 的因果下三角矩阵；fp16/bf16 输入、fp32 累加、单次舍入写回。
- **当前成绩**（生产报告，单次 msprof，`status=passed`，correctness 8/8）：

| workload | T_op (µs) | 理想流量下界 @1.6 TB/s | MBU | 相对初始基线变化 |
|---|---:|---:|---:|---:|
| mamba2-780m | **5.636** | 2.62 µs | **46.51%** | −55.4%（初始 12.643） |
| mamba2-2p7b | **7.420** | 5.24 µs | **70.66%** | −67.6%（初始 22.910） |
| mamba2-grouped-prefill | **41.695** | 47.19 µs | **113.17%** | −75.6%（初始 171.000） |

- **全 case 算术平均 MBU = 76.78%**（3 个 tune case 等权）；**按字节/时间加权 = 100.55%**。
- 当前判定：`exempt`（豁免路径：memory-bound 算子，按 MBU/实测地板判据；**正式豁免尚缺 GPU 持平对照与 3 次中位生产重跑**，见 §13）。
- **关键事实**：
  - grouped 已经跑在 **实测混合读写带宽 ~1.75 TB/s** 附近（MBU 113% 是对 1.6 TB/s 名义值算的，不是缺陷，报告已加注 `bandwidth-above-nominal-hbm(1.6)`）；
  - 2p7b 已越过早先估计的装箱下确界 8.8 µs，当前 **7.42 µs**；其剩余空间与 28 块上的任务装箱强相关；
  - 780m 的硬约束是 **16 个面板 < 28 个 Cube 核**，当前是单块串行处理一个完整面板（256 KB 读写），**46.51% MBU 是三者中最弱、也是算术平均 90% 的主要缺口**；
  - 设计层曾因为 `panels < 28` 缺并行度提出过 `[DESIGN_LIMIT]`，实际逐轮尝试后已把很多“拆块”路线实测否决（读放大、前导暴露、波次量化）。
- **请专家重点回答**：
  1. 780m 在“不增加块数/不引入跨核归约”的前提下，能否继续压面板串行链（Cube 侧 C/B 载入、fixpipe 写回、片上缓冲流水、或跨面板预取）？
  2. 780m 是否值得重新评估一种**低读放大的 chunk 内并行**（例如沿 `d_state` 拆分 + 规约、或不同于行带拆分的任务分解）？已有 split-K 实测 +208~+325% 字节被否决，是否有别的低代价形态？
  3. 2p7b 的两带（band0/band1）任务装箱在 28 块上已达到 min-max 重块 384 KB；是否还有“少一次 B 重读 / 两带共享 L1 / 不同粒度任务”的结构收益？
  4. 任何能提升全核并发下 **每核 GM 读写效率**（而非继续加并行）的硬件/工具链手段，是否适用于 780m / 2p7b？

---

## 1. 算子语义与契约（不可变）

### 1.1 数学定义

对每个 `(batch b, chunk c, group g)`，令 `Q = chunk_len`、`N = d_state`、`NC = S / Q`：

```text
Cb[l, n] = C_mat[b, c*Q + l, g, n]        (l ∈ [0, Q), n ∈ [0, N))
Bb[s, n] = B_mat[b, c*Q + s, g, n]        (s ∈ [0, Q), n ∈ [0, N))

cb[b, c, g, l, s] = Σ_{n=0}^{N-1} Cb[l, n] * Bb[s, n]    if s <= l
                  = 0                                     if s > l
```

即每 chunk 的**因果下三角** `tril(C @ Bᵀ)`。注意掩码方向：**保留 `s <= l`（含主对角线），严格上三角 `s > l` 强制精确 0**。

### 1.2 输入 / 输出契约

| 项 | 规格 |
|---|---|
| `C_mat`, `B_mat` | `[B, S, G, N]`，`float16` / `bfloat16`（同 dtype），`stride = (S·G·N, G·N, N, 1)`；`G > 1` 时行内 N 连续、行间跨 `G·N` |
| `cb`（输出） | `[B, NC, G, Q, Q]`，与输入同 dtype；末两维连续；由 `out_idx=-1` 新建**未初始化**，**kernel 必须写满整个输出（含严格上三角的 0）** |
| 约束 | `S = NC * Q`，`N >= 16`（一个 Cube K fractal）；tune case 中 `Q=256, N=128`，smoke 中 `Q=64` |
| 精度 / 数值 | 全程 fp32 累加，写回时单次舍入到 fp16/bf16；**严格上三角必须是精确 ±0 输出，不能用 `x * 0` 产生（`nan * 0 = nan` 会破坏契约）**；保留区域按 IEEE 传播 |
| 非连续输入 | 由 op wrapper 的 `.contiguous()` 归一（host 侧契约，不属于 kernel） |
| 测试容差 | `atol=rtol=1e-3` + 单输出 ulp 允许（与 Stage 3 相同，Stage 4 未改容差） |

### 1.3 源算子事实（迁移来源）

- 源实现：`/workspace/TileOPs/src/tileops/_kernels/mamba/ssd_chunk_coupling.py`（GPU TileLang，`tilelang.language`）
- 源仓参考实现：`ssd_chunk_coupling_fwd_ref`（`einsum("bcqgn,bcsgn->bcgqs")` + `tril` + cast），golden 只移植该参考实现，不复刻 NPU tiling，保证验证独立。
- 源算子优化手段：SMEM tiling、tensor-core `T.gemm`、K 分块、上三角 tile 跳过（`if s0 < l0+BL`）、掩码+cast 融合写回、严格上三角显式写 0、swizzle、`threads=128 + FullRow`、谓词补 0、三维 grid、`target_cache`、无跨块同步。
- 迁移时按 NPU 硬件重设计（见 DESIGN.md §0.5/§0.6）：L1/L0A/L0B/L0C + Cube + AIV epilogue、一维 grid 标量解码、K 循环 trip 置 0（不是 `if` 包 GEMM）、`dual_copy` L0C→UB→AIV 掩码→GM、`T.gemm(transpose_B=True)` 直接消费行式 `B`。

---

## 2. 平台、测量口径与目标

### 2.1 硬件 / 工具链

- 设备：`Ascend950PR_9579`，**28 Cube 核 / 56 Vector 核**，128 GiB HBM（单卡）
- 工具链：`ascend` 平台，**TileLang ascend 0.1.15，CANN 9.2.1**（compiler 12.3.0）
- 名义峰值（报告 `peaks_provenance`）：
  - Cube bf16/fp16：**378 TFLOPS**（实测 torch bf16 matmul 370.5 TFLOPS）；
  - 带宽名义值：**1.6 TB/s**（实测 `copy_` 512 MiB 读+写 1.424 TB/s；但 grouped 混合读写实测已达到 ~1.75–1.81 TB/s，模型字节与计数器偏差 ±0.02%，报告因此出现 MBU > 100% 的注记）；
  - Vector bf16/fp16：47 TFLOPS。
- 本算子 `arithmetic_intensity = 32`（FLOPs/Byte），被报告归为 **`class=memory`**；MFU 名义上限 `AI/balance = 13.54%`，所以 **MFU 不适用，主要指标是 MBU**（时延也列出）。

### 2.2 测量协议（所有轮次统一）

- 指标：`msopprof` kernel-only **`Task Duration(us)`**，命令核心参数
  `--launch-count=1 --warm-up=0 --aic-metrics=Roofline`；
  每次采集只跑**一次**算子调用（本算子每次调用只产生 1 个 kernel `main_kernel`，`T_op` = 全部 launch 之和 = 该单次 duration）；
- 不使用 NPU event / wall clock 作为最终依据（仅作为反证：perf4 的 wall-clock 交叉验证见下）；
- 小 shape（µs 级）噪声大：采用**同窗口交错多臂**（`tri_runner.py`）≥6 样本取中位；单次差异 <3% 按噪声判平局；
- 精度/正确性门：文件内 `--level L0`（9 例）/`L1`（8 例）/`L2`（4 例）/`boundary`（10 例）；生产报告另跑 pytest correctness 8/8；
- 测试环境：`TMPDIR` 必须指到容量足够的位置（曾因 `/tmp` 打满 msprof 失败）；用卡前 `npu-smi info`。

> ⚠️ 口径提醒：
> - 生产报告是**单次** msprof（仓规要求 3 次中位，本次交付标注“单次”，未补 3 轮）；
> - 交付包/团队 `01-验收总览` 的 `perf.mfu/mbu` 取的是**主 case**（grouped 113.17%），不是全 case 平均；按“平均 shape”口径应看下面的算术/加权平均；
> - 无 GPU 机器，GPU-vs-NPU 持平对比**尚未实测**（`exempt` 的正式证据缺口，见 §13）。

---

## 3. Workload Inventory 与当前性能

### 3.1 Tune / smoke case 全表

| workload_id | C/B shape `[B,S,G,N]` | Q | `panels = B·NC·G` | dtype | 走哪条 kernel 路径 | 块数 / 任务 | 必需 GM 流量 | FLOPs |
|---|---|---:|---:|---|---|---|---:|---:|
| `mamba2-780m-fp16` | `[1, 4096, 1, 128]` | 256 | **16** | fp16 | row-panel | 16 blocks × 1 面板 | 4,194,304 B | 134,217,728 |
| `mamba2-2p7b-bf16` | `[4, 2048, 1, 128]` | 256 | **32** | bf16 | half-panel | 28 blocks × (8 块 3 任务 + 20 块 2 任务，共 64 半面板) | 8,388,608 B | 268,435,456 |
| `mamba2-grouped-prefill-fp16` | `[3, 3072, 8, 128]` | 256 | **288** | fp16 | persistent | 28 blocks × (8 块 11 任务 + 20 块 10 任务) | 75,497,472 B | 2,415,919,104 |
| `ssd-chunk-coupling-smoke-{fp16,bf16}` | `[1, 128, 1, 64]` | 64 | 2 | fp16/bf16 | **v3 冻结回落**（只做精度） | 2 blocks | 不采集性能 |

> `必需 GM 流量` = 每个面板读 C/B 各 `Q·N·2 B`（128 KB）+ 写输出 `Q²·2 B`（128 KB）= 256 KB/面板；这是**契约下界**（C/B 只许读一遍、输出所有 `Q²` 元素必须写，含上三角 0）。grouped = 288 × 256 KB = 75.5 MB，与报告 `roofline_bytes` 完全一致。

### 3.2 当前生产报告数字（`20261203_052906_725766_SSDChunkCouplingFwdOp`，status=passed）

| case | T_op (µs) | 流量下界 (bytes/1.6TB/s) | 实测达成带宽 | MBU（报告，对 1.6 TB/s） | MFU（参考，不适用） |
|---|---:|---:|---:|---:|---:|
| mamba2-780m | **5.636** | 2.62 µs（差 2.15×） | 0.744 TB/s | **46.51%** | 6.30% |
| mamba2-2p7b | **7.420** | 5.24 µs（差 1.42×） | 1.130 TB/s | **70.66%** | 9.57% |
| mamba2-grouped-prefill | **41.695** | 47.19 µs（已低于名义下界） | 1.811 TB/s | **113.17%** | 15.33% |

汇总口径：

| 口径 | 数值 | 计算 |
|---|---:|---|
| 算术平均 MBU（等权 3 tune case） | **76.78%** | `(46.512 + 70.659 + 113.169) / 3` |
| 加权 MBU（总字节 / 总时间，再除 1.6 TB/s） | **100.55%** | `88.080 MB / 54.751 µs = 1.609 TB/s`，`/1.6` |
| 算术平均 T_op | 18.25 µs | `(5.636+7.420+41.695)/3` |

生产报告注记：
- `mamba2-grouped-prefill`：`bandwidth-above-nominal-hbm(1.6): measured counters match model bytes (+-0.02%); mixed read+write peak ~1.75 TB/s, not L2, not a defect`；
- 三个 case 均有：`memory-bound: MFU is capped at AI/balance = 13.54% by HBM bandwidth`；
- `invalid=0`，`blocked=0`，`profiler_valid=true` 3/3。

### 3.3 精度 / 正确性现状

- 生产报告：correctness **8/8 passed**，failed 0；
- 文件内分层精度（本轮生效件）：L0 **9/9**、L1 **8/8**、L2 **4/4**、boundary **10/10**，`max_diff = 0.125`（1 个 bf16 ulp，与基线同容差）；
- `verify_equiv.py`（设计期机器验证）：O1（select+cast 融合）、O2（掩码索引强度缩减）、O3（上三角 tile K-trip 置 0）均 `EQUIV_PASS`，最大 ulp 差 0、违反率 0；乘法掩码 `v * cond` 因 `nan*0=nan` 被证伪（E3，28/64 违反）。

---

## 4. 当前实现结构（`183d65c8…`）

文件：`examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`（自包含，含 golden + 分层测试 + main）。

### 4.1 工厂与分派（compile-time，`lru_cache` 按 shape 特化）

```text
_ssd_chunk_coupling_kernel(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
    panels = batch * num_chunks * n_groups
    if panels > 28:                        # TUNED_PERSISTENT_MIN_PANELS
        if panels <= 32:                  # TUNED_HALF_PANEL_MAX
            -> _ssd_chunk_coupling_kernel_half_panel   # 28 块，2 带/面板，字节平衡装箱
        else:
            -> _ssd_chunk_coupling_kernel_persistent   # 28 块，整面板 round-robin
    else:
        -> _ssd_chunk_coupling_kernel_row_panel        # grid = panels，一块一个面板
```

所有工厂入口先做 `_tile_shape(chunk_len, d_state)`：`BL` 从 `(128,64,32)` 取第一个整除 `Q` 的；若 `Q // BL != 2`（smoke Q=64 → `Q//BL=1`），回落到**冻结的 Stage-3 工厂 `_ssd_chunk_coupling_kernel_v3`**（代码与数值完全未动）。

### 4.2 几何与资源（当前 tune case：`Q=256, N=128, BL=128`）

- **Block / tile 分解**：一个面板输出 `256×256` 分成 2×2 个 `128×128` 块：
  - `(0,0)`、`(1,1)`：对角带（含因果边界）→ 再拆成 4 个 `64×64` 子块；
  - `(1,0)`：严格下三角整块 → **Cube fixpipe 直接 L0C→GM**（fp32→dtype cast 在 fixpipe，零 AIV）；
  - `(0,1)`：严格上三角整块 → **精确零写回**（UB 小零缓冲多次 `dual_copy`）。
- **对角 128 带内 64×64 子块**：
  - `(0,0)` 角块：掩码 epilogue（row-panel / half-panel 走 SimdVF；persistent 走原 SimtVF）；
  - `(1,0)` 严格下三角子块：fixpipe 直存；
  - `(1,1)` 角块：掩码 epilogue；
  - `(0,1)` 严格上三角子块：零写回。
  → **需要逐元素掩码的元素数从 `Q·BL` 减半到 `Q·BL/2`**（只有两个对角 64×64 角块）。
- **L1（每块 128 KB）**：4 个 `(BL, N)` 缓冲 `cl1a/cl1b/bl1a/bl1b`（各 `128×128×2 = 32 KB`）。先加载 `C[0:BL]`/`B[0:BL]`（band 0），做 band0 计算；再发 `C[BL:2BL]`/`B[BL:2BL]` 加载（源序在 band0 之后，依赖关系让第二半载入与 band0 计算重叠）。
- **L0A/L0B（各 49,152 B / 65,536 B = 75%）**：`x0/y0 (128,128)` 32 KB + `x1/y1 (64,128)` 16 KB；**无 K 循环**（`N=128` 一次装完；`T.gemm(..., transpose_B=True, clear_accum=True)`）。
- **L0C（114,688 B / 262,144 B = 43.8%）**：`a1 (128,128)` fp32 64 KB + `b0/b1/b2 (64,64)` fp32 各 16 KB。多个累加器按 Python 展开的 tile 序列交替，使下一 tile GEMM 与上一 tile epilogue 由 auto-schedule 重叠。
- **UB（每 AIV ~15 KB / 253,952 B）**：`cvh (32,64)` fp32 8 KB、`coh (32,64)` dtype 4 KB、`zq (8,128)` 2 KB、`zc (8,64)` 1 KB。
- **AIV 分工**：`sid = T.call_extern("int64", "asc_get_sub_block_id")`，`cd = sid * 32` 把局部行号换算回全局行号；每个 AIV 持有 64×64 角块的一半（32 行 × 64 列），keep 判据 `j - i <= cd`（原始掩码索引强度缩减后的形式）。
- **掩码 epilogue（row/half 路径）**：`_corner_epilogue_simd` 用 `T.SimdVF`，每行 64-lane fp32 寄存器：
  `vci(0,"int32")` 建 lane 索引 → `vcmps(jvec, i+cd, "le")` 得谓词 → `vsel(x, +0.0, keep)`（**位选择，不是乘法**）→ `vcvt(dtype, ROUND_R)` → `vsts(PK_B32)`。
- **零块**：`zh = TUNED_ZERO_SLICE = 8` 行零缓冲，经 `dual_copy` 重复 `BL/(2*zh)` 次写出，避免之前整块 `BL/2` 行 SIMT fill 的 1.4 µs/块。

### 4.3 三条非回落路径的任务映射

1. **row-panel（`panels <= 28`，当前 780m）**
   - `grid = panels`，一块一个完整面板，`bb/bc/bg` 标量解码；
   - 一个块内完成 4 个 `128×128` 块 + 对角带 64 子块；没有跨面板循环（16 块 = 0.57 波，只有 16 个 Cube 核工作）；
   - 是当前 780m 5.636 µs 的实现。
2. **persistent（`panels > 32`，当前 grouped）**
   - `grid = 28`（每物理 Cube 核一块），`nlocal = max(ceil((panels - bid)/28), 0)`，`pid = bid + w*28`（round-robin）；
   - 缓冲声明在任务循环外，靠循环携带的缓冲区复用让任务 `n+1` 的 C/B 载入覆盖任务 `n` 的 epilogue 写回；
   - **任务体与 row-panel 一致，但 epilogue 仍是原 SimtVF 位与实现（未换 SimdVF）**：grouped 在带宽屋顶（AIV 非临界路径），为保持 grouped 编译产物与基线同一对象、避免回退，故意不动。
3. **half-panel（`28 < panels <= 32`，当前 2p7b）**
   - 每个面板切成两个 128 行带：band0（输出行 `[0,128)`）和 band1（输出行 `[128,256)`）；`ntasks = 2*panels = 64`，在 28 块上分配；
   - **字节平衡装箱**：每个 band0 任务总流量 128 KB（读 64 KB + 写 64 KB），每个 band1 任务 160 KB（读 96 KB + 写 64 KB）；
     64=8×3+20×2，其中 8 个重块全装 3 个 band0（`3×128 = 384 KB`），其余 20 块 2 个任务；384 KB 是该 64 任务集合在 28 块上的 min-max 下确界；
   - **读放大**：band1 重读 `B[0:128)`，每面板读 160 KB（vs 原 128 KB，读 1.25×），总流量 288 KB / 面板（vs 256 KB，总 1.125×）；
   - 对角角块使用同一个 `_corner_epilogue_simd`；权重 `128/160 KB` 的装箱在编译期断言完整性（每个面板恰好覆盖 band0+band1）。

---

## 5. 七轮调优过程（perf1 → perf7）与每轮裁决

> 所有轮次均只看 **msopprof `Task Duration`**；早期轮用 `wl3/grouped` 主导，后期同时覆盖三个 tune case。每轮都做 `--level all` 精度门（容差不变）。

### 5.1 Round 总表（工作目录 `examples/ssd_chunk_coupling_perf*`）

| 轮次 / 任务目录 | 起点（3 case：780m / 2p7b / grouped，µs） | 主要候选与结果 | 采纳 / 最终 |
|---|---|---|---|
| **Stage 3 基线**（`20261123_135638` 报告） | 12.643 / 22.910 / **171.060** | 设计原始实现：`grid=B·NC·G·nlt·nst`（grouped 1152 块），每块一个 128×128 tile，`dual_copy` + SimtVF 掩码 + `dual_copy`；AIV 占 83% 忙比、GM 0.54 TB/s（1.5R 重读） | — |
| **perf1**（`ssd_chunk_coupling_perf`） | 13.208 / 23.041 / 173.076 | ① `c-ul` epilogue 按 tile 类分派（严格下三角 fixpipe、严格上三角零、仅对角掩码）→ **136.577（−21.1%）** 采纳；② `c-rp` 行面板 + 双 L0C 累加器 → **90.204（−34.0%）** 采纳；③ `c-rp-z8` 8 行零缓冲 → **82.541（−8.5%）** 采纳；④ 掩码乘法×cond 更快但 **语义不等价（nan×0）否决**；BL=64 tile 311.826 且 L0 失败否决 | 行面板版，生产报告 `20261124_151020`：8.504 / 16.038 / **83.188**（MFU 61.79%） |
| **perf2**（`ssd_chunk_coupling_perf2`） | 8.472 / 16.284 / 84.284（vs 生产 83.188） | ① `c-band` 原始 fp32 位与掩码 `bits & -pred` → 80.444（采纳）；② `c-diag64` 对角 128 带拆 64×64（严格下三角→fixpipe，掩码元数减半）→ 73.985（采纳）；③ `c-d64band` 合并 → 67.341（−20.1%）；④ `c-pf` 面板拆 4 个半幅 L1 缓冲、第二半在 band0 后发载入 → **55.545（−17.5%）** 采纳 | 半幅缓冲版本，报告 `20261125_183730`：6.160 / 11.808 / **54.664** |
| **perf3**（`ssd_chunk_coupling_perf3`） | 6.075 / 11.664 / 55.428 | ① `c-band` 行带拆分（一块=128 行带，块数×2）→ **8.860 / 12.794 / 82.158**（−10%…−48%）**否决**；② `c-hoist` 零块提前发射 → 平局（<1%）；③ 零块切片 16/32 → 回退 4–5%；④ 本轮未新增分派，**保持** | 同 perf2；产出 `perf_feedback.md`（[DESIGN_LIMIT] 候选；指出 `panels < 28` 并行度不足） |
| **perf4**（`ssd_chunk_coupling_perf4`） | 6.120 / 11.278 / 54.947（本会话复测） | ① `c-persist-always` persistent 28 块 + 轮转（所有几何）→ 6.526（+6.6%）/ 9.783 / 43.967：方向有效但 780m 回退（任务循环包装 +3.6%）；② **`c-persist-gt28`** 仅 `panels > 28` 走 persistent → 6.045 / **9.633** / **44.387**，采纳；③ 3 组独立证据（搬运字节相同、块数×任务数=288、profiler-free 墙钟同向）排除口径问题；④ MFU 越界 119.9% 被证为验收模型用 vector 峰值/1.6 TB/s 分母失配，非采集缺陷 | persistent 版本 `605aca4c…`，报告 `20261201_071820`：6.017 / 9.713 / **43.187** |
| **perf5**（`ssd_chunk_coupling_perf5`） | 6.017 / 9.713 / 43.187 | ① 2p7b 半面板方案：朴素取号 8.898、字节平衡 **8.721**（采纳）；② 32 整面板装 16 块 9.357（差）；③ 半面板装 16 块 11.446（差）；④ 装箱再平衡 8.790→8.721；⑤ 780m/grouped 同产物（编译对象一致）不回退 | 半面板版本 `d32578ef…`，报告 `20261202_084203`：6.017 / **8.721** / 42.482 |
| **perf7**（`ssd_chunk_coupling_perf7`） | 6.106 / 8.145 / 43.352（同窗口噪声） | 角块掩码 epilogue `SimtVF → SimdVF`（64-lane 寄存器 `vci/vcmps/vsel/vcvt/vsts(PK_B32)`）：row-panel 4 处 + half-panel 4 处，**persistent 和 v3 逐字节不动**；780m **5.527（−9.48%）**、2p7b **7.355（−9.70%）**、grouped 43.099（−0.58%，噪声）→ 全部精度通过 | **最终生效件 `183d65c8…`**，生产报告 `20261203_052906`：**5.636 / 7.420 / 41.695** |

### 5.2 从最开始的下降轨迹

| 阶段 | 780m (µs) | 2p7b (µs) | grouped (µs) | 主要机制 |
|---|---:|---:|---:|---|
| Stage 3 基线 | 12.643 | 22.910 | 171.060 | 每 tile 一块，AIV 串行 + 重读 |
| perf1 后（报告） | 8.504 | 16.038 | 83.188 | tile 类 epilogue + 行面板 + 双累加器 + 零切片 |
| perf2 后（报告） | 6.160 | 11.808 | 54.664 | 掩码位与 + diag64 + 4 半幅 L1 预取 |
| perf4 后（报告） | 6.017 | 9.713 | 43.187 | persistent 28 块 + 轮转（grouped 收益最大） |
| perf5 后（报告） | 6.017 | 8.721 | 42.482 | 2p7b 字节平衡半面板装箱 |
| perf7 / 最终（报告） | **5.636** | **7.420** | **41.695** | 角块 SimdVF（row+half 路径） |
| 总下降 | **−55.4%** | **−67.6%** | **−75.6%** | |

---

## 6. 已采纳的手段（可复用经验）

| # | 手段 | 作用范围 | 实测收益 / 证据 |
|---|---|---|---|
| 1 | **epilogue 按 tile 类分派**：严格下三角→Cube fixpipe 直存（无 AIV）、严格上三角→精确零块、只有对角 tile 走掩码 | 所有路径 | grouped 173.1→136.6 µs（−21.1%）；fixpipe 直存 0.39 vs AIV cast 2.14 µs/tile（5.5×） |
| 2 | **一块一个 (b,c,g) 行面板**：C/B 整 panel 一次进 L1（读放大 1.5R→1.0R），多个 L0C 累加器交替，Python 展开多 tile 序列让 auto-schedule 重叠 GEMM 与 AIV epilogue（`aic+aiv → max`） | row-panel / persistent / half-panel | 136.6→90.2 µs（−34.0%） |
| 3 | **对角 128 带拆成 64×64 子块**：只有两个角块需掩码；严格下三角子块进 fixpipe、严格上三角子块进零块 | row / half | 掩码元素减半；84.3→73.99 µs（−12.2%） |
| 4 | **掩码用原始 fp32 位模式按位与** `bits & (cond ? -1 : 0)`（无分支，且 `nan & 0 = +0.0` 保持精确零语义） | 早期 row-panel / persistent | 84.3→80.4 µs（−4.6%） |
| 5 | **8 行零缓冲 + 重复 `dual_copy`**（而非整块 SIMT fill） | 所有路径 | 90.2→82.5 µs（−8.5%）；避免 1.4 µs/块 fill |
| 6 | **4 个半幅 L1 缓冲 + 第二半在 band0 后发载入**（自动调度让尾部载入覆盖 band0 计算，消掉段前停等） | row / persistent / half | 67.3→55.5 µs（−17.5%） |
| 7 | **persistent 28 块 + round-robin**（仅 `panels > 28`）：消除尾波；288 块→28 块，8 块 11 任务/20 块 10 任务；任务循环携带缓冲复用实现跨面板流水 | persistent（grouped） | 54.9→42.9 µs（−22.0%）；产出 1.69–1.81 TB/s |
| 8 | **半面板任务粒度 + 字节平衡装箱**（仅 `28 < panels <= 32`）：每个面板切 2 个 128 行带，64 任务到 28 块，重块装 3 个 band0（384 KB 上限） | half-panel（2p7b） | 9.71→8.72 µs（−10.2%）；将长尾从 1 整面板 512 KB 降到 3 个轻带 384 KB |
| 9 | **角块 SimdVF**：`vci → vcmps("le") → vsel(+0.0) → vcvt(ROUND_R) → vsts(PK_B32)`，每行 64-lane 寄存器 | row / half（注意 persistent 故意不动） | 780m −9.48%（6.106→5.527）、2p7b −9.70%（8.145→7.355）；`max_diff=0.125` 不变 |
| 10 | **按 dispatch 路径切分支**（只改 row/half-panel；persistent/v3 函数体逐字节不变） | 工程纪律 | grouped/smoke 编译产物与基线同一对象，把“不回退”变成编译产物级保证 |
| 11 | **shape 特化 compile-time 分派**（`lru_cache` + 工厂按 `panels` 选路径） | 所有 | grid 必须是编译期常量；避免 per-call host 分支 |

---

## 7. 已实测否决 / 已关闭的方向（不要重复踩）

> 下表每一项都有 msopprof 数字或编译/语义证据；但注意：其中部分是在**旧 grid / 旧 epilogue 结构**下测的，专家如需重开请先确认前提已变化。

| 方向 | 实测 / 结果 | 否决理由（根因） |
|---|---|---|
| 掩码改乘法 `x * cond` | 更快（例如 80 vs 84、78.7 vs 82.5）但**精度/语义不等价** | `nan * 0 = nan`，破坏“严格上三角精确 0”契约；`verify_equiv.py` E3 28/64 违反 |
| 全 tile 都用 Cube fixpipe 直存 | 不可行（Cube 不能施加因果掩码） | 必须第二遍遍历清零（+20% 写 + 全网格二遍扫描）；只允许无掩码的严格下三角/子块用 |
| L0C 非零 origin 切片 / 行条带 L0C 上三角 | 编译拒绝：`CheckCompactL0Region` | L0C 源 region 必须零 origin；`T.clear` 对 `shared.l0c` 不支持、对 UB 极慢（8k 元素 fill 让 90→383 µs） |
| `BL=64` tile 替换 `BL=128` | 311.826 µs，且 L0-6 fail | 块数 4×、每块固定代价主导 |
| 行带拆分（每块=128 行带，块数 ×2） | perf3：**780m 6.08→8.86（+46%）、2p7b 11.66→12.79（+10%）、grouped 55.43→82.16（+48%）** | 读放大 1.25×（band1 重读 B[0:BL)）+ 每块前导暴露 + 波次反而变差（32 块在 28 核=2 波） |
| 零块提前发射（c-hoist） | 6.036 / 11.084 / 55.58 vs 6.075 / 11.664 / 55.428 | 平局（<1%），不采纳 |
| 零块切片高度 16 / 32 行（减少 store 次数） | 6.35/6.36、11.92/11.51、57.6/58.0 | 回退 4–5%，store 次数不是主因 |
| `panels <= 28` 也走 persistent | 780m +3.6%（`nb=16`）或 +6.6%（28 块全走），6.12→6.53 | 任务循环包装本身有成本；且 16 面板无法创造更多任务；只在 `panels>28` 下才正收益 |
| 2p7b 装成 16 块 × 2 整面板（整除无长尾） | 9.357 µs | 少 12 核换整除，单块 512 KB，比半面板差 |
| 2p7b 半面板装 16 块（每块 4 任务，完全均匀） | 11.446 µs | 16 核带宽/并行不足，差于 28 块 3/2 任务 |
| 2p7b 四分面板（64 行带） | 未全面实测；估算每面板读 352 KB（1.375×），4 带读取放大更重 | perf5 §5 判不划算，未提交 |
| grouped 尾波再拆（288=28×10+8 的 8 块拆半） | 未采纳 | grouped 已在 1.69–1.81 TB/s 内存屋顶；拆半引入 1.25× 读放大，尾块富余带宽被其余核吸收 |
| 深度 2 面板预取 / 2 面板/块（P3b） | 设计探针 9.81 vs 9.51；43.07 vs 42.41（均略差） | L0C/L0A 预算共享 + 负载/调度代价，收益为负；未重试 |
| 跨核 chunk 内并行 / split-K（`d_state` 拆分 + 规约） | perf3/perf5 记录：**额外字节 6.25×，实测 +208% ~ +325%** | 归约需要额外 GM 写/读/第二遍或原子；perf3 `[DESIGN_LIMIT]` 文档也指出这是设计层改动（设计原否决“N≤128 单核可累完”只考虑了大 shape） |
| 零块填充也换 SimdVF | 未提交（按估算排除） | 每元素指令太少（~1 条/lane、8 步），单次 VF 进入固定开销 0.3–0.6 µs 会吃掉收益（`CONST-950-simdvf-call-floor`） |
| persistent（grouped）也换角块 SimdVF | 故意未改 | grouped 是内存带宽屋顶，AIV 非临界；保持函数体逐字节不变可保证 grouped 编译产物/性能不被改变 |
| 手写跨核 flag / 持久流水 + 显式同步 | 未采用（本算子只用 auto-schedule + 缓冲复用） | 平台文档：手工跨核 flag/复杂同步未认证；且本算子中等 shape 缺的是并行度，不是每核启动摊销 |
| `T.Pipelined` / 自动多缓冲 | 当前结构未用；历史上设计期 `num_stages=2` 被后续行面板/Python 展开的显式 tile 序列取代 | 需注意后端 flag/同步配对；本算子目前的流水来自缓冲依赖与自动调度 |

---

## 8. 当前瓶颈的实测分解

### 8.1 grouped（288 面板，带宽屋顶）

- 41.695 µs 完成 75.5 MB → **1.811 TB/s**；报告模型字节与硬件计数器差 ±0.02%，混合读写实测峰值 ~1.75 TB/s（perf4 墙钟交叉验证：单发 53.9→39.3 µs、连发 50 次 45.55→31.20 µs，同向；perf5/7 逐轮交错验证）。
- 结论：**已经贴着 GM 带宽下界**；总流量 256 KB/面板是契约最小值（C/B 各读一遍 128 KB + 输出全写 128 KB，含上三角 0），没有可省的字节。
- 剩余只有：尾波量化（288 任务在 28 块上 10/11 不均匀）、或提高每核有效带宽（硬件/工具链层）。任何拆分会增加读放大，且已有实测回退。

### 8.2 2p7b（32 面板，half-panel 装箱）

- 7.420 µs，MBU 70.66%；对比流量下界 5.24 µs（1.42×）。
- 当前已是最优 2-band 装箱的 min-max：64 任务中 8 个重块承担 3 个 band0（384 KB），20 个轻块 2 个任务（256–320 KB）；**最重块 384 KB** 是该任务集的数学下界（若给重块塞一个 band1 则 416 KB，更差）。
- 在 perf7 之前，7.36 µs 已经低于 perf5 估算的“半面板装箱下界 8.8 µs”——说明 AIV 角块掩码原本被计入了墙，SimdVF 打掉了那一段，现在又逼到 Cube/搬运侧。
- 剩余墙：band0/band1 任务各自有载入前导和写回，任务之间的流水只有同一个块内的循环携带缓冲；重块 384 KB 串行 3 个 band0，单块时间限制整体 wall。
- 还有一个天然限制：band1 必须重读 `B[0:128)`（每面板读 160 KB），这是按行带切分换并行度/负载的固定代价（总流量 1.125×）。

### 8.3 780m（16 面板，row-panel，**最弱 case**）

- 5.636 µs，MBU 46.51%；对比流量下界 2.62 µs（**2.15×**）。
- 结构事实：16 个面板 < 28 个 Cube 核 → **硬件并行度只用了 16/28 = 57%**；单块处理整个 256×256 面板，块内是串行的多 tile 链：
  - 先载入 `C[0:128]`/`B[0:128]`（band0 64 KB 读）；
  - 做 band0 的 4 个子块，再载入 `C[128:256]`/`B[128:256]`；
  - 做 (1,0) 128×128 fixpipe、band1 4 个子块、最后 (0,1) 128×128 零写回；
  - 总计 128 KB 读 + 128 KB 写 = 256 KB/块。
- 实测分解（perf3 的逐块，SimdVF 前；perf7 后角块 AIV vec 降到约 0.4 µs/面板）：
  - AIC ~4.38 µs：**mte2 2.01**（128 KB 读，约 55 GB/s/核）、**fixpipe 1.11**（写回）、mte1 0.85、cube 0.78、scalar 0.87；
  - AIV ~5.24 µs（pre-SimdVF：vec 2.05、mte3 1.20、scalar .94；post-SimdVF vec ~0.4）。
- perf7 的记录明确写：**780m 的墙现在回到 AIC 侧（mte2 + fixpipe）**，剩余改动需动 Cube 侧 C/B 载入与 fixpipe 存储（例如面板内 L1 复用、GM→L1 双缓冲），属结构级，未做。
- 另外，16 块并发时聚合带宽只有 0.744 TB/s（1.6 TB/s 的 46%），而 grouped 满核时 1.8 TB/s：说明**不是 HBM 总带宽不够，而是活跃块数少 + 单块串行链暴露**。

---

## 9. 尚未解决的问题 / 请专家判断的方向

> 下面是**日志中未见完整验证**的假设，不是已证收益；请专家按物理约束排优先级。

### 9.1 780m（优先级最高：算术平均的主要缺口）

1. **面板串行链的片上流水**（不改并行度/块数）
   - 当前 4 个 L1 半幅缓冲 + Python 展开 tile 序列已让第二半 load 与 band0 重叠；但 C/B 首半 load（64 KB）仍是块前导，fixpipe 写回（1.11 µs）在 AIC 关键路径上。
   - 可评估：GM→L1 双缓冲/预取（是否需要手写、在本工具链是否许可）、把 band1 的 load 再提前、fixpipe 写回与下一子块 GEMM 的重叠、或减少 fixpipe 次数/合并写回。
   - 注意：本平台手工跨核 flag 未认证；本算子当前靠 auto-schedule；需先做 compile-only + 拦截生成码（`asc_sync_wait` 配对/flag id）。
2. **提高活跃块数 / 低读放大拆分**
   - 现有“行带拆成 2 块”实测 +46%（8.86 µs），因为 32 块在 28 核上分 2 波、前导暴露、读放大 1.25×。
   - 可评估：**用 28 块（而非 32 块）承载 16 面板×2 带=32 任务**的另一种装箱（24 块 1 任务 + 4 块 2 个 band0 任务，重块 256 KB），是否能在不增加总从核数的情况下把活跃块从 16 提到 28；或者沿 `N=128`（d_state）做**极低代价的部分和规约**（但已有 split-K 额外字节 6.25×/+208~+325% 的基线，需要新的算法形态）。
   - 可评估：Vector 核（56 个）能否承担一部分 panel/写零（纯输出上三角的零写回不需要 Cube）以减轻 AIC fixpipe？注意当前写零已走 AIV `dual_copy`（UB→GM），而 fixpipe 是非零数据写回；Vector 路线可能需额外同步或重复读，需核算。
3. **单块工作切分**：把 128×128 的 `(1,0)` 或零写回移出关键路径、或者用 `dual_copy` 分片策略/不同 `sid` 映射减少 AIV 访存；这些属于结构级，需要设计文档/生成码支持。
4. **减少每个面板的 GM 流量不可能**（契约下界 256 KB/面板），所以只能靠并行度/流水/有效带宽。

### 9.2 2p7b

1. 当前 2-band 装箱在 28 块上已经达到 min-max 384 KB；是否有更高阶的“任务混合/不均分”（例如让某些块只做 store/零块？）或改变 band 划分（按列切、按 128 输出行 + 共享 B 载入）能减少 band1 重复读 32 KB（96→64 KB）？
2. 4 带（64 行）方案：读放大更高（约 1.375×），但任务数 128 使 28 块装箱更均匀、每任务更小、可深度 2 流水；perf5 未实测，是否值得用 SimdVF 后的新结构重测？
3. 是否可以让同一块的 band0 与 band1 共享已载入的 `B[0:128)`（需要把同一面板的两个 band 放同一块——但会让 4 块承担整面板 512 KB，又回到长尾；或者跨任务 L1 保留/共享？L1 是块私有，无法跨块共享）。

### 9.3 grouped

- 已在 1.8 TB/s 贴顶，总字节是信息论下界；建议只考虑“尾波是否可再平衡/是否能把零写回用更低代价路径”而不增加读；预计空间 <2–3%，且跨窗口噪声 ±5% 会淹没改动。

### 9.4 通用（全 case）

- 生产报告单次 vs 3 次中位：需要补 3 次中位 + GPU 同输入对照（本机无 GPU，正规豁免要求的缺口）。
- `MBU` 的分母：名义 1.6 TB/s、实测 copy 1.424 TB/s、混合读写 ~1.75 TB/s；对外报告/验收应明确用哪个分母（当前报告用 1.6 + 注解；若改用 1.75，grouped 会变为 ~103%，算术平均也会变，需团队统一口径）。
- `T.Pipelined` / 手工双缓冲 / 跨核 flag 的可用边界与工具链陷阱，需专家/平台确认（见 §11 陷阱）。

---

## 10. 关键工具链陷阱与工程约束（做下一步前先看）

1. **掩码必须用 select/位选择，不能用乘法**：`nan*0=nan` 破坏严格上三角精确 0 的契约；位与 `bits & (cond ? -1 : 0)` 与 `vsel(x, +0.0, keep)` 均等价且保持 +0.0。
2. **AIV sub-block id 必须用 `T.call_extern("int64", "asc_get_sub_block_id")`**；`T.Vector(vector=2) as sid` 在本工具链会编译通过但返回不确定错误值（已入 trap / repro）。
3. **`T.Kernel` 只接受一维 grid**；三维/动态 grid 不可用；所有 grid 必须是编译期常量（所以按 `panels` 在工厂内分派、`lru_cache`）。
4. **SimdVF helper 三条纪律**：值必须 `T.simd._bind(...)`、语句必须 `T.evaluate(...)`、分支/缓冲赋值留在 prim_func body。否则 `Unresolved call tl.simd.pset` 或 `vsts` 静默丢弃（perf7 首版踩过）。
5. **L0C 源 region 必须零 origin**（`CheckCompactL0Region`）；不能做 `dk_c[:,64:128]` 之类偏移切片；fixpipe 直存只适合完整零 origin accumulator。
6. **`T.dual_copy` 是 L0C→UB 的唯一认证形态**（单 AIV 路径未认证）；L0C→UB 不允许跨 dtype（必须 fp32→UB fp32，再在 UB cast）。
7. **不可假设 `out_idx=-1` 输出预置零**：kernel 必须先写满输出（包括上三角 0）。
8. **非连续输入由 wrapper `.contiguous()` 归一**；kernel 不处理 stride 非标准输入。
9. **shape 分派边界**：`Q // BL != 2`（如 smoke Q=64）必须走冻结 v3 工厂；`panels` 分派阈值 `28`/`32` 是编译期常量，改动需同时改编译期断言/装箱覆盖检查。
10. **测量噪声**：6 µs 级 case 单次采样有 ±5% 漂移（甚至双峰）；必须多轮交错（`tri_runner.py`）取中位；`/tmp` 空间不足会让 msprof 报告失败（用 `TMPDIR=/workspace` 等）。
11. **不能直接用历史数字做小改动判据**：跨窗口 grouped 41.2↔44.5、2p7b 8.2↔10.5 波动；要同窗口 A/B/B/A 或交错多臂。
12. **不要手写跨核 flag / 复杂同步**：平台文档未认证；当前实现全用 auto-schedule + 缓冲依赖；若下一步要手工同步，先做单点 compile/codegen 验证并保留可回滚分支。
13. **迭代/预算纪律**：每轮只改一个主要点；先 compile-only + L0（29? 本算子 L0 9 例）→ `--level all`（31 例）→ 小样本 → 3 轮冷测；变快但门禁红一律作废。

---

## 11. 复现与产物索引

### 11.1 关键文件

| 类型 | 路径 |
|---|---|
| 设计文档（冻结，含源算子解读 §0、算法调研 §1.6、预算 §4.5、分核 §5.5） | `examples/ssd_chunk_coupling/_ssd_chunk_coupling_kernel/DESIGN.md` |
| 设计检视 | `examples/ssd_chunk_coupling/_ssd_chunk_coupling_kernel/REVIEW.md` |
| 通过/等价验证 | `examples/ssd_chunk_coupling/_ssd_chunk_coupling_kernel/verify_equiv.py` |
| 当前生效 kernel（含 golden/分层测试/main） | `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`（`183d65c8…`） |
| 生效前备份（pre-simd、pre-halfpanel、pre-persistent、pre-round2 等） | 同目录 `history_version/` |
| Stage 3 原始件 | 同目录 `_ssd_chunk_coupling_kernel.py`（Stage 3，非 perf_opt） |
| 各轮调优日志（证据最全） | `examples/ssd_chunk_coupling_perf*/perf_opt/opt_log.md`（perf / perf2 / perf3 / perf4 / perf5 / perf7） |
| 各轮结构化性能记录（append-only） | `examples/ssd_chunk_coupling_perf*/perf_opt/perf_records.jsonl` |
| perf3 设计层反馈（[DESIGN_LIMIT]，已路由） | `examples/ssd_chunk_coupling_perf3/perf_opt/perf_feedback.md` |
| 生产报告（当前最终） | `examples/TileOPs/reports/tileops/20261203_052906_725766_SSDChunkCouplingFwdOp/` |
| 工作负载清单（5 例） | `examples/ssd_chunk_coupling_perf5/perf_opt/workload_inventory.json` 等 |
| 测试 | `examples/TileOPs/tests/ops/test_mamba.py`（`-k ssd_chunk_coupling`，8 例） |
| 交付包（团队仓副本） | `/tmp/opencode/aca/03-算子交付/SSDChunkCouplingFwdOp/`（MANIFEST / 验收报告 / kernel / perf / tests / precision） |

### 11.2 复现命令模板（示例）

```bash
cd /workspace/tilelang-mlir-ascend-950
source .agents/platforms/toolchains/ascend/env-950pr.sh
export TMPDIR=/workspace TMP=/workspace TEMP=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-ssd
export TILEOPS_TASK_DIR=examples/TileOPs

# 精度门
/workspace/venv-ascend950/bin/python3 \
  examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py \
  --level all

# 单次 msprof（msopprof Task Duration）
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
npu-smi info   # 确认单卡空闲
/workspace/venv-ascend950/bin/python3 -m tileops.reporting.cli run \
  --op SSDChunkCouplingFwdOp --prof-mode msprof \
  --pytest-arg=-k --pytest-arg=ssd_chunk_coupling
```

> 调优轮次的同口径 A/B 工具在各 `examples/ssd_chunk_coupling_perf*/perf_opt/` 下：`bench_one.py`、`tri_runner.py`、`ab_runner.py`；直接复用 perf5/perf7 的 runner 可保持“`--launch-count=1 --warm-up=0 --aic-metrics=Roofline`、每次调用 1 个 kernel、交错多臂取中位”的同一口径。

### 11.3 当前版本的关键 SHA

| 件 | sha256 |
|---|---|
| 最终生效 `_ssd_chunk_coupling_kernel.py` | `183d65c8ea2857660c2c05be385dffb97726f7d9ff151e7dd3b017872d3f5f2b` |
| perf7 前备份（pre-simd） | `a22417e492ab768704e9a44953f3211938c067460063629fd77e2dfd3848a1dd` |
| perf5 前备份（pre-halfpanel） | `605aca4c89c9e8bc82b1daef6178839087f93d6610ad24c4543c38899ee6d253` |
| perf5 半面板版本（perf7 前） | `d32578ef7ec9b0e320d3c30afa29eca9a9c020dfd4553942611121f5dd40f9c1` |

---

## 12. 对专家的问题清单（按优先级）

1. **780m**：在 256 KB/面板的流量下界和 16 面板 < 28 核的物理事实下，能否通过 **Cube 侧流水/预取/写回重叠** 把 5.636 µs 向 2.62 µs 下界推进？具体哪些路径（GM→L1 双缓冲、fixpipe 与其他 GEMM 重叠、L1 复用）在本平台工具链合法？
2. **780m 并行度**：是否存在**低读放大**的 28 核利用方式（区别于已 +46% 的行带拆分和 +208%+ 的 split-K）？例如用 Vector 核承担零区写回、或 28 块承载 32 个半任务但以整面板共享缓冲的变体？
3. **2p7b**：384 KB 重块已经是最优 2-band 装箱下界；是否值得改任务数/粒度（如 4 带）或用跨任务 L1 保留，换取更均匀的块负载和流水？需量化读放大与 prologue 代价。
4. **grouped**：是否认同已是带宽屋顶、无需继续投入？如果不是，哪些实验能证明还能超过 ~1.8 TB/s（或证明 1.6 TB/s 名义分母才是验收口径）？
5. **验收口径**：`MBU` 分母用名义 1.6 TB/s 还是实测混合峰值 1.75 TB/s？全 case 算术平均 vs 加权平均以哪个为准？3 次中位 + GPU 持平如何补齐？
6. **是否值得重开旧方向**：perf3 行带拆分、perf5 四带、perf4 深度 2 预取等是在旧 epilogue/旧 grid 下否决的；在 SimdVF 后的当前版本，有没有哪一项的前提已变化而应重测？

---

## 13. 已知限制 / 需如实披露

- 生产报告为**单次** msprof（团队仓规要求 3 次中位，本次未补）；各调优轮次内部是交错多臂中位，但生产验收只跑了 1 次。
- **无 GPU 对照**：正式豁免要求 GPU 同 shape/同 dtype 3 次中位加速比 ≥1.0×；当前交付包写“GPU 对比待补”，严格按团队 `02-验收口径` 只能算“待补证据”，不能当作正式已达标。
- 交付包 MANIFEST 的主 case MBU 是 **grouped 113.17%**，不是全 case 平均 **76.78%**；口径切换需团队统一（当前文档已列出两者）。
- 性能数字受跨窗口设备噪声影响（grouped ±5%、2p7b 8.2↔10.5、780m ±3%）；引用历史数字时需注意窗口。
- 当前代码 `N=128` tune 路径把整个 N 一次载入 L0（无 K 循环）；若未来 `N` 更大或非整除，需核对缓冲容量/回落策略（`_tile_shape` 与 v3 的边界需重新评估）。
- 本算子未做手写跨核同步，依赖 auto-schedule；任何新引入的手工同步/双缓冲都需单独做同步配对与 codegen 验证。

---

## 14. perf8 实测结果（2026-12-17）

> 任务：`examples/ssd_chunk_coupling_perf8`（gate 4 pass，phase DONE，perf_iteration count=3 / last_improvement=0 / no_improve=3）；最终件 = 基线 `183d65c8…`，部署件未改。三个候选均为 780m row-panel 单点探针，2p7b/grouped 函数体与生成源码逐字节未变。

| 分支 | 改动 | 780m 同窗口交错 3 轮中位 | 结论 |
|---|---|---:|---|
| **P0** `ccedd9f3…` | 第二半 `cl1b/bl1b` 的 `T.copy` 提前到首半 load 之后 | 5.607 → **5.627 µs（+0.36%）** | config_no_gain：生成码 4 条 `nd2nz` 提前但 pipe event 队列已是异步，标量早已排队；MTE2 起始时间未变 |
| **P1** `c388e3c6…` | band1 的 128×128 严格下三角 `a1`（GEMM+fixpipe 直存）后置发射 | 5.464 → **5.569 µs（+1.92%）** | config_no_gain：基线生成码里 `l0c2gm` 已与后续独立 GEMM 并行（M/FIX 独立队列），后置只是 AIC/AIV 再平衡（aic 3.88→4.28、aiv 4.34→4.10） |
| **P2** `eae22e25…` | 28 块承载 32 个半带任务（4 块 2×band0 + 24 块 1 任务；读放大 1.125×） | 5.582 → **5.728 µs（+2.62%）** | config_no_gain：24 个单任务块降到 aiv 3.0–4.0 µs，但 4 个重块 4.22–5.00 µs（> 基线 max 4.68）；重块 AIV 写指令数（80 KB / 28 条 MTE3）与 flag-id 高水位溢出同步导致变慢；仅 L0 9/9 后按工单停 |

**新增实证**：
1. 同 pipe DMA 的 Python 发射顺序重排不产生重叠收益；需要跨 pipe 依赖消解或多缓冲。
2. 生成码层面 fixpipe 直存已与后续独立 GEMM 并行；当前 AIC 串行链来自**单缓冲 `x1/y1` 的 MTE1↔M 交替**与**单缓冲 `cvh` 的 FIX↔AIV 交替**，要动需要加缓冲/改结构（本工单外，工具链/风险未验证）。
3. 28 块半带装箱按 GM 字节平衡不足够，AIV 重 epilogue 任务应按 AIC/AIV 分别计时并配轻量任务。
4. 780m 三支探针均 <3% 且偏慢；结论与专家回复的“精准外科手术、先压 780m”一致，但当前**不改缓冲结构的低风险手术空间已实测收窄**；要继续只剩“加缓冲/改结构/跨核流水”这一类高成本方向，或转向验收闭环（3 次中位、口径统一、GPU 对照）。

---

## 15. perf9 结构探针结果（2026-12-17）

> 任务：`examples/ssd_chunk_coupling_perf9`（gate 4 pass，phase DONE，perf_iteration count=2 / last_improvement=0 / no_improve=2）；最终件 = 基线 `183d65c8…`，部署件未改。本轮按“先看生成码，再方案 2；方案 1 仅 compile-only”执行。

### Phase 0 生成码分析（row-panel，780m 几何）

- **cvh/coh 单缓冲 WAR 确实存在**：4 个角块均有 FIX→V RAW wait；单缓冲 `cvh` 产生 **3 处 V→FIX WAR wait**（C2/C3/C4 的 `asc_copy_l0c2ub` 前等待上一角块 AIV 读完），`coh` 另有 3 处 `MTE3→V` wait。
- **x1/y1 单缓冲**：每侧 L0 = 49,152/65,536 B（75%）；6 个 64×64 子块 MTE1↔M 严格交替（每次 `mmad` 后 notify、下一子块 load 前 wait 同一 event，距离 1 子块）。
- flag id 水位：MTE1→M 6、M→MTE1 4、M→FIX 6、FIX→M 2、MTE2→MTE1 3、V→MTE3 6、MTE3→V 2、intra 最大 22；无高水位告警/`asc_lock`。
- grouped/half-panel 生成源码 sha：`ec1dbb94…` / `a31309de…`，与基线一致；persistent/half-panel/v3/dispatch 函数体逐字节未动。

### P0：`cvh/coh` UB 静态双缓冲（4 角块交替 `cvh0/coh0`、`cvh1/coh1`）

- compile/codegen：成功，UB 27,648 B；V→FIX WAR 3→2 处（距离 1→2 角块），coh MTE3→V 距离 1→2 角块；event 最大 id 不变（6），无溢出。
- 精度：`--level all` L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`。
- 同窗口交错 3 轮（780m）：5.415 → **5.344 µs（−1.31%）**；MBU 48.41→49.05%；aiv mean 4.361→4.192，max aiv 4.649→4.593；aic mean 3.921→3.890，max aic 4.176→4.282。
- 判定：**config_no_gain（<3%）**，未采纳。

### P1：`x1/y1` L0A/L0B 静态双缓冲（仅 compile-only，不跑设备）

- 容量：`x0/y0 32,768 + x1/y1 16,384 + x1b/y1b 16,384 = 65,536/65,536 B（100%）`，未超；编译成功，无容量墙/高水位/`asc_lock`。
- 生成码：L0A/L0B 偏移 0/32768/49152；**MTE1→M 依赖距离 1→2 子块**（x1b/y1b 首次使用无 wait）；M→MTE1 event 水位 5→4。
- 状态：**compile-only 成功但无设备性能/精度证据，未采纳**；是下一轮唯一还有明确机制支撑的实机候选。

**结论**：生成码证明了“方案 2 的 WAR 缝隙”存在，但静态双缓冲只拿到 −1.31%（AIV 降了、AIC max 略升，未过 3% 门）；`x1/y1` 双缓冲在 100% L0 容量下编译与调度合法、依赖距离确实拉长，建议下一步把它做成 perf10 实机验证（可同时试一试 P0+P1 组合），不再重复本轮已关闭的低风险方向。

---

## 16. perf10 实机结果：组合双缓冲成功（2026-12-17）

> 任务：`examples/ssd_chunk_coupling_perf10`（gate 4 pass，phase DONE，perf_iteration count=2 / last_improvement=4.77 / no_improve=0）；**winner = 组合双缓冲** sha `9b6aecaf…`；**已于 2026-12-17 采纳为部署生效件**（旧版 `183d65c8…` 备份在 `history_version/_ssd_chunk_coupling_kernel_pre_perf10_combo.py`）。conductor 已亲跑 `--level all`：L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`，`[PRECISION_PASS]`（222.5 s）。

### 候选与结果（同窗口交错多臂中位）

| 分支 | 改动 | 780m（T_op / Δ / MBU） | 结论 |
|---|---|---:|---|
| **P0** `38b22eed…` | `x1/y1` L0A/L0B 静态双缓冲（每侧 65,536/65,536 B = 100%，无容量墙/高水位/asc_lock） | 5.498 → 5.414 µs（−1.53%）；MBU 47.68→48.42% | **config_no_gain（<3%）**；生成码 M→MTE1 依赖距离 1→2 子块，aic mean 3.911→3.583、aiv mean 4.358→4.213，但 780m AIV 尾段仍主导 |
| **P1** `9b6aecaf…` | **组合：`cvh/coh` UB 双缓冲 + `x1/y1` L0 双缓冲**（全静态双版本、无手写 flag） | 三臂窗口 base 5.758 / P0 5.396 / P1 **5.141 µs** ⇒ vs base **−10.72%**、vs P0 **−4.72%**；final 窗口 base 5.389 → **5.132 µs（−4.77%）**，MBU 48.64→**51.08%** | **winner**；3/3 配对轮同向；`--level all` 全过 |

### final 窗口全量复核（winner `9b6aecaf…` vs baseline `183d65c8…`）

| workload | base (µs) | final (µs) | Δ | 证据 |
|---|---:|---:|---:|---|
| mamba2-780m-fp16 | 5.389 | **5.132** | **−4.77%** | 3/3 配对轮更快；aic mean 3.889→3.538、fixpipe 1.014→0.923、aiv mean 4.324→3.947；AIC max 4.173→3.941、AIV max 4.632→4.402 |
| mamba2-2p7b-bf16 | 7.448 | 7.294 | −2.07%（噪声，无回退） | half-panel 生成源码 sha `a31309de…` 与基线逐字节相同 |
| mamba2-grouped-prefill-fp16 | 43.432 | 43.029 | −0.93%（噪声，无回退） | persistent 生成源码 sha `ec1dbb94…` 与基线逐字节相同 |

- 机制：两条串行链同时解除后才见组合收益——`cvh/coh` 双缓冲把 `V→FIX` WAR 等待 3→2 处、距离 1→2 角块；`x1/y1` 双缓冲把 M→MTE1 依赖距离 1→2 子块；AIV max 4.632→4.402、AIC max 4.173→3.941。
- 重要经验：780m 这类 <20 µs、16/28 核活跃小 shape，单点 −1.5%~−4.7% 的改动会被窗口噪声（同文件基线在 5.389/5.498/5.758 间摆动）覆盖；必须同窗口三臂（base + 单点 + 组合）一次裁决。P0 单独 −1.53% 未过门，但组合相对 P0 再快 4.72%。
- 下一步：把 `9b6aecaf…` 采纳到部署 kernel（备份 `183d65c8…`），重跑 pytest + 生产 msprof 报告，再看 780m 生产 MBU 是否从 46.51% 提到约 48.5%+；grouped/2p7b 编译产物不变。


---

## 17. perf10 生产采纳与 3 次中位（2026-12-17）

- 部署件：`.../ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` = winner `9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d`；旧版备份 `history_version/_ssd_chunk_coupling_kernel_pre_perf10_combo.py`（`183d65c8…`）。
- 回归：`pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q` → **8 passed, 4 deselected**；部署件 `--level all` → L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`。
- 3 次生产报告（均 `status=passed`、correctness 8/8、invalid=0、blocked=0）：
  - `20261217_024635_463301`：5.214 / 7.524 / 44.372 µs
  - `20261217_024840_778011`：5.101 / 7.277 / 42.273 µs
  - `20261217_024952_053878`：5.151 / 7.338 / 47.535 µs

| case | 3 次中位 T_op | 3 次中位 MBU | range（t_op µs） | vs 旧单次报告（20261203） |
|---|---:|---:|---|---|
| mamba2-780m | **5.151 µs** | **50.89%** | 5.101–5.214 | **−8.60%**（5.636→5.151） |
| mamba2-2p7b | **7.338 µs** | **71.45%** | 7.277–7.524 | −1.11%（7.420→7.338，生成源码未变） |
| mamba2-grouped-prefill | **44.372 µs** | **106.34%** | 42.273–47.535 | +6.42%（41.695→44.372，窗口波动；生成源码未变） |

- 汇总（3 case 中位）：算术平均 MBU **76.23%**，加权 MBU **96.82%**。
- 说明：grouped 三次范围 42.273–47.535 µs（跨窗口/整机波动大），而 persistent 生成源码 sha `ec1dbb94…` 与基线逐字节相同，判定非代码回退；团队仓 `perf/` 已改为 3 次中位 + 原始值留档，`MANIFEST.yaml` 取主 case（grouped）3 次中位（mfu 0.1440 / mbu 1.0634）。
- 剩余缺口：GPU 同 shape/同 dtype 参考对照（需 GPU 机器）；MBU 分母/报告注记口径已更新为报告自带的 `bandwidth-above-nominal-hbm(1.6)` 说明。

---

## 18. perf11 按 case 定向优化：grouped 成功、2p7b 双缓冲反向（2026-12-17）

> 任务：`examples/ssd_chunk_coupling_perf11`（gate 4 pass，phase DONE，perf_iteration count=2 / last_improvement=9.59 / no_improve=0）；baseline = 部署件 `9b6aecaf…`；final = `a6ce765d…`（仅 persistent 改动）。部署件尚未采纳本轮（待 2p7b 进一步优化后合并）。

### Phase 0 grouped 诊断（28 块 ×10–11 面板）
- AIC：mean 38.8–43.8 µs；`mte2` 21.6–26.9 µs（50–58 GB/s/核）、`fixpipe` 20.4–25.0 µs；`mte2+fixpipe ≈ aic_time` ⇒ 几乎串行。
- AIV：mean 39.1–44.2 µs；`vec` 恒 21.076 µs（旧 SimtVF 角块）、`mte3` 19.2–23.7 µs；`vec+mte3 ≈ aiv_time` ⇒ 几乎串行。
- 达成 1.59–1.79 TB/s，对比报告注记本机 1:1 混合峰值 1.99–2.15 TB/s ⇒ 12–26% 可回收；单缓冲 `cvh/coh` 与 `x1/y1` 的 WAR 距离均为 1。

### 候选结果
| 分支 | 改动 | 目标 case | 同窗口交错 3 轮 | 结论 |
|---|---|---|---:|---|
| **P0** `3980478b…` | 移植 `cvh/coh`+`x1/y1` 双缓冲到 `half_panel` | 2p7b | 7.403 → **7.792 µs（+5.25%，3/3 更慢）**；`aic_mte2` 2.790→3.116 | **拒绝/回滚**：运行时 band 分支 + L0 100% 使 MTE2 恶化 |
| **P1** `a6ce765d…` | 移植 `cvh/coh`+`x1/y1` 双缓冲到 `persistent` | grouped | 41.476 → **37.500 µs（−9.59%，3/3 同向）**；三窗口合并中位 42.065→**37.671 µs（−10.45%）**，MBU 112.17→**125.26%**，带宽 1.79→**2.00 TB/s** | **winner**（`mte2+fixpipe` 41.89→55.40 µs、`vec+mte3` 40.27→47.96 µs，均 > wall 37.50 ⇒ 串行变重叠） |

### final 全量复核（winner `a6ce765d…` vs baseline `9b6aecaf…`）
- 780m 5.114→5.204 µs（+1.15%，row_panel 生成源码 `53d4d710…` 逐字节相同 ⇒ 窗口噪声）；2p7b 7.307→7.388 µs（+0.92%，half-panel 生成源码 `a31309de…` 相同 ⇒ 窗口噪声）；grouped 43.401→36.804 / 41.570→38.429（−15.20% / −7.56%）。
- `--level all`：L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`。
- 结论：**780m 已提升（perf10），grouped 已提升（perf11，−10.45%）**；**2p7b 本轮双缓冲移植反向，需另开定向优化（perf12）**。

---

## 19. perf12：2p7b half-panel 定向优化（三 case 全部提升）

> 任务：`examples/ssd_chunk_coupling_perf12`（gate 4 pass，phase DONE，perf_iteration count=3 / last_improvement=4.37 / no_improve=0）；baseline = perf11 最终件 `a6ce765d…`（已含 780m row-panel + grouped persistent 组合双缓冲）；winner = `fbe122d4…`（仅 `half_panel` 改动）。部署件尚未采纳，待 3 次生产验证。

### Phase 0 2p7b 诊断
- 任务装箱：重块 8（3×band0，384 KB）、lightA 8（band0+band1，288 KB）、lightB 12（2×band1，320 KB）；重块决定 wall。
- 重块 `aic mean 6.183 µs` = `mte2 3.375 + fixpipe 1.185 + mte1 0.964 + cube 0.698`，四 pipe 几乎串行；AIV 主要等 FIX→V flag。
- 每 band 反解：band0 `mte2≈1.125 / fix≈0.395 / mte1≈0.321 / cube≈0.233`；band1 `mte2≈1.440 / fix≈0.703 / mte1≈0.566 / cube≈0.543 µs`。
- 生成码：每个原语前重复计算归约分支（247 个 if），单 L1 输入集使下一任务 MTE2 等上一任务 MTE1 读完。

### 候选
| 分支 | 改动 | 精度/编译 | 2p7b 同窗口 3 轮 | 结论 |
|---|---|---|---:|---|
| **P0** `25fc9ea3…` | half-panel 仅 `cvh/coh` 双缓冲 | `--level all` 失败（L0-5 device error 507015） | blocked | **回滚**：`coh` 双缓冲触发 InsertSync 跨任务 MTE3↔V + 4 路 intra 协议死锁；仅 `cvh` 可运行 |
| **P1** `1cc4dbb8…` | heavy 3×band0 静态展开 + 每任务独立 L1 槽（6×32 KB）+ hoist 6 条 nd2nz；light 循环不变 | 编译过、L0 9/L1 8/L2 4/boundary 10 全过，`max_diff=0.125` | 合并 7.489→7.153 µs（−4.49%，7/9 配对同向） | valid candidate；heavy aic mean 5.832→4.693、mte2 2.999→1.948 |
| **P2** `fbe122d4…` | P1 + half-panel 局部 `zh=16` 零写回粒度 | 全过（`max_diff=0.125`） | 合并 7.495→**7.177 µs（−4.24%，8/9 配对同向）**；三窗口 −6.40% / −4.06% / −4.37% | **winner / merged** |

### 最终三 case 复核（`r_final` 同窗口，最终件 `fbe122d4…`）
| workload | base (µs) | final (µs) | Δ | MBU base→final | 证据 |
|---|---:|---:|---:|---:|---|
| mamba2-780m | 5.107 | 5.069 | −0.74%（噪声） | 51.33→51.72% | row_panel 生成源码 `53d4d710…` 与 baseline 逐字节相同（perf10 收益保留） |
| mamba2-2p7b | 7.505 | **7.177** | **−4.37%** | 69.86→73.05% | **perf12 winner**；heavy aic mean 6.38→4.63、mte2 3.40→2.43、aiv max 6.86→5.55 |
| mamba2-grouped-prefill | 38.998 | 37.682 | −3.37%（噪声） | 121.00→125.22% | persistent 生成源码 `0e2c6b81…` 与 baseline 相同（perf11 −10.45% 收益保留） |

**至此三个 tune case 均有真实提升来源**：780m ← perf10 row-panel 组合双缓冲（旧生产 5.636→5.151 µs，−8.6%）；2p7b ← perf12 half-panel heavy 展开 + L1 staging/预取 + `zh=16`（同窗口 −4.37%，三窗口 −4.06~−6.40%）；grouped ← perf11 persistent 组合双缓冲（−9.59%~−15.20%，合并中位 −10.45%，带宽 1.79→2.00 TB/s）。

---

## 20. perf11+12 合并采纳与 6 次生产验证（2026-12-17）

- 部署件更新为 `fbe122d4e88a43219fa8b0303fcb6cf421d59b6b5f1b360053d067212c71847b`（= perf12 final：row_panel 组合双缓冲 + persistent 组合双缓冲 + half_panel heavy 展开/L1 staging/`zh=16`）；旧部署件 `9b6aecaf…` 备份 `history_version/_ssd_chunk_coupling_kernel_pre_perf11_12.py`。
- `pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q` → 8 passed, 4 deselected；部署件 `--level all` → L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`。
- 6 次生产 msprof 报告（均 passed / 8/8 / invalid=0）中位：
  - 780m **5.0485 µs / MBU 51.93%**（旧 3 次中位 5.151 → −1.99%；每次 4.999–5.556）
  - 2p7b **7.3535 µs / MBU 71.30%**（旧 3 次中位 7.338 → +0.21%，噪声平区；旧原始单次 7.420 → −0.9%；同窗口受控 A/B −4.24%、8/9 配对同向；6 次 range 7.140–7.756）
  - grouped **38.616 µs / MBU 122.22%**（旧 3 次中位 44.372 → −12.97%；每次 37.532–39.723）
- 6 次中位汇总：算术平均 MBU **81.82%**（旧 76.23 → +5.59pt）；加权 MBU **107.90%**（旧 96.82 → +11.08pt）；相较原始 20261203 单次报告三 case 均提升：5.636→5.0485（−10.4%）、7.420→7.3535（−0.9%）、41.695→38.616（−7.4%）。
- 说明：2p7b 代码收益（同窗口 −4.24%）被生产单发高方差掩盖；grouped 6 次稳定在 37.5–39.7 µs（persistent 组合双缓冲后 1.9–2.0+ TB/s）。

---

## 21. perf13：grouped persistent 再优化（SimdVF 角块 + 局部 zh=16）

> 任务：`examples/ssd_chunk_coupling_perf13`（gate 4 pass，phase DONE，perf_iteration count=3 / last_improvement=4.53 / no_improve=0）；baseline = `fbe122d4…`（perf10/11/12 组合）；winner = `256677b3…`（仅 `persistent` 改动）。部署件尚未采纳，待生产验证。

### Phase 0 诊断（baseline grouped 37.213 µs / MBU 126.8% / ~2.03 TB/s）
- AIC：`mte2 30.2–31.3`、`fixpipe 26.4–28.1`、`mte1 ~8.8`、`cube 8.53`；`mte2+fixpipe > aic_time` 已部分重叠但未满。
- AIV：`vec 22.2 µs`（仍为旧 `T.SimtVF` 4 角块，58% 占用）、`mte3 27.9–28.5`（2.55 µs/任务）；`vec+mte3 > aiv_time`；AIC max 与 AIV max 仅差 0.4–1.5 µs ⇒ 两侧共同成墙，且慢 SimtVF 反压 AIC `l0c2ub` 的 FIX→V wait。
- 零写回：每任务每 AIV 20 条 store（4 角块 16 KB + 16 条零写回 24 KB），零写回占 80% 指令数、60% 写字节；L1 单组输入使任务间有依赖等待。

### 候选结果
| 分支 | 改动 | persistent 生成码 | wl3 同窗口 3 轮 | 结论 |
|---|---|---|---:|---|
| **P0** `dd93e225…` | 4 角块 `T.SimtVF` → `_corner_epilogue_simd`（复用 `cvh0/coh0/cvh1/coh1` 双缓冲） | `0e2c6b81…`→`6cb994a5…` | `r1_p0` 36.913→**34.616（−6.22%，3/3）**；其余 5 窗 −9.61/−6.90/−6.09/−3.14%；`vec 20.82→5.00`、aiv mean 35.28→32.56、aic mean 34.67→32.23 | improved |
| **P1** `701bcd1a…` | 仅 persistent 局部 `zh=16`（零写回循环 4/4/8→2/2/4） | `de3983f9…` | 38.504→38.508（+0.01%，2/3 配对） | config_no_gain |
| **P2** `256677b3…` | P0 + 局部 `zh=16` | `636251fc…` | `r3_p2` 37.707→**34.824（−7.65%）**；`r3_p2_b` 37.916→**34.749（−8.35%）**；`r3_p2_c` 38.119→**34.842（−8.60%）**；vs P0 3/3 窗口中位更低 | **winner** |

### 最终复核（`r_final` 同窗口，winner `256677b3…`）
- grouped：37.257→**35.568 µs（−4.53%）**，MBU 126.65→**132.66%**（~2.12 TB/s）；跨 4 窗口 −7.65/−8.35/−8.60/−4.53%，11/12 配对同向；aic mean 34.73→31.97、aiv mean 35.17→32.42、vec 20.83→5.43。
- 780m/2p7b：row_panel/half_panel 生成源码逐字节与 baseline 相同（`53d4d710…`/`bd0b7d35…`），无代码回退；`--level all` L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`。

---

## 22. perf13 生产采纳与 3 次中位（2026-12-17）

- 部署件：`256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e`（= perf13 final：persistent 角块 SimdVF + 局部 zh=16；row_panel/half_panel 不变）；旧版 `fbe122d4…` 备份 `history_version/_ssd_chunk_coupling_kernel_pre_perf13.py`。
- 回归：pytest 8/8；部署件 `--level all` L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`。
- 3 次生产报告（均 passed / 8/8 / invalid=0）：`20261217_070307_284283` / `070413_567020` / `070519_914427`。
  - 780m 中位 **5.143 µs / MBU 50.97%**
  - 2p7b 中位 **7.336 µs / MBU 71.47%**
  - grouped 中位 **35.192 µs / MBU 134.08%**（三次 34.888–35.874，全部低于旧 6 次 range 37.532–39.723；达成带宽 2.145 TB/s，贴近 2.0–2.15 上沿）
  - 3 次中位汇总：算术平均 MBU **85.51%**（上次 81.82 → +3.69pt）；加权 MBU **115.48%**（上次 107.90 → +7.58pt）。
- 780m/2p7b 生成源码与旧部署件逐字节相同（`53d4d710…`/`bd0b7d35…`），其 3 次中位 +1.87%/−0.24% 属窗口噪声；grouped 明确 −8.87%。
