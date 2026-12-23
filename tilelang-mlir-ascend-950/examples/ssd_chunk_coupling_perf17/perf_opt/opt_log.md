# SSDChunkCouplingFwdOp — perf17：L2 缓存提示（三个调优路径的 C/B 输入读取）

- 冻结基线：`deployed_baseline.py`，sha256 `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e`（部署件未改，sha 同）
- 候选：`l2_hints.py`（`make_l2_hints.py` 生成）
- 平台/口径：Ascend950PR_9579，CANN 9.2.1，TileLang ascend 0.1.15；`msopprof --launch-count=1 --warm-up=0 --kernel-name=main`，取 `OpBasicInfo.csv` 的 `Task Duration(us)`；同窗口交错 A/B，每轮每 workload 每臂 1 次采集。
- MBU 定义（用户指定）：MBU = 声明字节数 ÷ 1.6 TB/s ÷ 实测设备忙碌时间 × 100%；声明字节数取自算子的 manifest/contract：780m 4,194,304 B；2p7b 8,388,608 B；grouped 75,497,472 B。平均 MBU 为三个官方 case 等权算术平均。

## 0. 实现（只改 L2 缓存提示，不改计算/掩码/零填充/输出/网格）

`T.copy(..., l2_cache_ctrl=...)`（TileLang `tilelang/ascend/language/copy_op.py`：`NORMAL_PREF=3`、`NOTALLOC_KEEP=4`）：

| 路径 | C 读取 | B 读取 | 替换点 |
|---|---|---|---:|
| 780m row-panel | `NOTALLOC_KEEP` (4) | `NOTALLOC_KEEP` (4) | 4 |
| grouped persistent | `NOTALLOC_KEEP` (4) | `NOTALLOC_KEEP` (4) | 4 |
| 2p7b half-panel | `NOTALLOC_KEEP` (4) | `NORMAL_PREF` (3) | 11 |

v3 工厂与所有输出写回（cb）未动。

## 1. compile-only 生成码核对（`logs/verify_codegen.log`、`profiles/codegen_l2/report.json`）

归一化 `asc_load_l2_cache_mode>(n)` 后，base 与候选的生成源码逐字节相同（除 cache mode 外无任何变化）：

| 路径 | 生成码 sha base → cand | 仅 cache-mode 变化 | base GM→L1 mode | cand GM→L1 mode |
|---|---|---|---|---|
| row_panel | `53d4d7107d2c…` → `1d10ac0aec8f…` | ✅ | C|0:2, B|0:2 | C|4:2, B|4:2 |
| persistent | `636251fc29a6…` → `2fdd3c6356b8…` | ✅ | C|0:2, B|0:2 | C|4:2, B|4:2 |
| half_panel | `bd0b7d35aca2…` → `3a46957e4c1f…` | ✅ | C|0:5, B|0:6 | C|4:5, B|3:6 |

## 2. 精度门（`--level all`，`logs/l2_hints_level_all.log`）

L0 9/9、L1 8/8、L2 4/4、boundary 10/10 全部 PASS，`[PRECISION_PASS] max_diff=0.125`（rc=0，169.5 s）。

## 3. A/B 测量

### 3.1 三 workload 五轮窗口 `wl123_l2hints.json`（5 轮交错）

| workload | arm | 原始 samples (µs) | 中位 (µs) | MBU | Δ 中位 | 配对更快 |
|---|---|---|---:|---:|---:|---:|
| 780m | base | 5.115 / 5.268 / 5.135 / 5.172 / 5.033 | 5.135 | 51.05% | — | — |
| 780m | l2 | 5.149 / 5.031 / 4.944 / 5.230 / 5.184 | 5.149 | 50.91% | +0.27% | 2/5 |
| 2p7b | base | 6.895 / 7.515 / 7.264 / 7.048 / 7.406 | 7.264 | 72.18% | — | — |
| 2p7b | l2 | 6.979 / 7.110 / 7.222 / 7.163 / 7.696 | 7.163 | 73.19% | −1.39% | 2/5 |
| grouped | base | 80.667 / 35.392 / 40.460 / 35.515 / 35.468 | 35.515 | 132.86% | — | — |
| grouped | l2 | 28.828 / 27.463 / 28.653 / 28.359 / 28.335 | 28.359 | 166.39% | **−20.15%** | **5/5** |

- 平均 MBU（等权）：base **85.36%** → l2 **96.83%**；平均耗时 15.971 → 13.557 µs；weighted MBU 114.89% → 135.36%。
- grouped 的 base 第 0 轮 80.667 µs 为明显离群值（超过中位 2×），中位不受影响；去掉该轮后 base 中位 35.47 µs，结论不变。
- `L2Cache.csv`（perf17 raw profile）读数显示 policy 已生效：grouped 的 aic close_miss/far_miss 从 base 73,730/73,728 变到 l2 147,456/147,456（NOTALLOC_KEEP 绕过分配，miss 计数口径变化），同时 wall −20.15%。

### 3.2 780m/2p7b 九轮补测 `wl12_l2hints_r9.json`（9 轮交错）

| workload | arm | 原始 samples (µs) | 中位 (µs) | MBU | Δ 中位 | 配对更快 |
|---|---|---|---:|---:|---:|---:|
| 780m | base | 5.261 / 5.123 / 5.352 / 5.177 / 5.147 / 5.108 / 5.308 / 5.140 / 5.164 | 5.164 | 50.76% | — | — |
| 780m | l2 | 4.991 / 5.012 / 5.105 / 4.992 / 5.063 / 4.990 / 5.051 / 5.052 / 5.080 | **5.051** | **51.90%** | **−2.19%** | **9/9** |
| 2p7b | base | 7.464 / 7.307 / 7.250 / 7.251 / 7.534 / 7.314 / 7.393 / 7.435 / 7.387 | 7.387 | 70.97% | — | — |
| 2p7b | l2 | 7.436 / 7.118 / 7.162 / 7.715 / 7.180 / 6.970 / 7.007 / 6.947 / 7.422 | **7.162** | **73.20%** | **−3.05%** | **7/9** |

九轮补测确认 780m 的 L2 提示收益真实（9/9 配对更快，−2.19%），2p7b 为 −3.05%（7/9 配对更快）；比 5 轮窗口的 −1.39% 更清楚，但仍小于用户报告的 −4.94%（可能为测量窗口/时钟条件差异）。

### 3.3 最终确认版平均 MBU（`profiles/final_mbu_summary.json`）

口径：780m/2p7b 取九轮补测中位，grouped 取五轮窗口中位（5/5 配对更快，−20.15%）。

| case | base 中位 / MBU | l2 中位 / MBU | Δ 中位 |
|---|---|---|---:|
| 780m | 5.164 µs / 50.76% | 5.051 µs / 51.90% | −2.19% |
| 2p7b | 7.387 µs / 70.97% | 7.162 µs / 73.20% | −3.05% |
| grouped | 35.515 µs / 132.86% | 28.359 µs / 166.39% | −20.15% |
| **等权算术平均 MBU** | **84.86%** | **97.16%** | **+12.30 点** |
| **加权 MBU** | **114.53%** | **135.69%** | +21.16 点 |
| **平均耗时** | 16.022 µs | 13.524 µs | −15.6% |

- 对比用户报告（base 85.57% → l2 100.01%）：方向与 grouped 大幅收益一致；我们测到的 grouped l2 为 28.359 µs（MBU 166.39%，用户 27.261 µs / 173.09%）、2p7b 为 7.162 µs（用户 6.961 µs），780m 为 5.051 µs（与用户 5.078 µs 接近）。差异集中在 grouped/2p7b 的绝对耗时（约 3–4%），可能来自窗口时钟/环境或候选细节差异；在本次测量的同一环境下，最终平均 MBU 为 **97.16%**（基线 84.86%）。
- 候选 `l2_hints.py` 已实现并验证（生成码仅 cache-mode 变化、`--level all` 精度通过），尚未覆盖部署件 `_ssd_chunk_coupling_kernel.py`（仍为 256677b3）；是否采纳为正式件待用户确认。
