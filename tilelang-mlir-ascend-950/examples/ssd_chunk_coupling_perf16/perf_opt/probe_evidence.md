# SSDChunkCouplingFwdOp — perf16 探针证据汇总

数据来源：

- `perf_records.jsonl`（5 行）
- `profiles/wl1_probes16.json` + `profiles/wl1_probes16/` 原始 profile 目录（25 captures：5 arms × 5 rounds）
- `profiles/prod_protocol.json` + `profiles/prod_protocol/`（生产新口径 9 captures × 10 native samples）
- `profiles/codegen/r0/report.json`（`codegen_check.py` 四路径生成码 sha 与计数）
- `logs/`（采集 stdout、精度门日志、`pipe_summary_r0.txt`、`codegen_r0.log`）
- 冻结基线：`deployed_baseline.py` sha256 `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e`（部署件未改，sha 同）

> 说明：perf16 只测了 780m 一个 workload（五臂 × 5 轮），所以 `perf_records.jsonl` 是 **5 行**（每行带 5 个轮次样本），不是 perf15 的 18 行（perf15 是 4 个窗口 × 多 workload × 多臂）；下面同时给出 25 次 capture 的逐臂原始 samples 与生产新口径的 9 次 capture × 10 samples 原始清单，可直接按相对口径复算。

---

## 1. `perf_records.jsonl`（5 行）与配对方向、噪声带

### 1.1 5 行原始记录

| candidate_id | artifact_path | artifact_sha256 | workload_id | phase | 中位 (µs) | samples_us (5 轮) |
|---|---|---|---|---|---:|---|
| baseline-256677b3 | `deployed_baseline.py` | `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e` | mamba2-780m-float16 | baseline | 5.091 | [5.106, 5.091, 5.082, 5.084, 5.114] |
| probe1-row-zh16 | `p1_row_zh16.py` | `9f6cf1afd60b8ac1be0b778082d62d76bb7d11dfa0676fb178afd4d4b8ac9f4a` | mamba2-780m-float16 | candidate | 5.149 | [5.111, 5.085, 5.178, 5.474, 5.149] |
| probe-offload-zh8 | `offload_zh8.py` | `1c89dfa3a47ce4d2be8ec7d48e4e4d8d03b8b772d51e16e4c0826d77673b2bf8` | mamba2-780m-float16 | candidate | 4.973 | [5.082, 4.973, 4.911, 4.904, 5.080] |
| probe-offload-zh16 | `offload_zh16.py` | `77c709345f95a5312d326cf03ae20d1f9cf089685879d638503d508327405e54` | mamba2-780m-float16 | candidate | 4.951 | [4.886, 4.951, 5.050, 4.904, 5.342] |
| control-same-code | `control_same_code.py` | `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e` | mamba2-780m-float16 | candidate | 5.108 | [5.310, 5.058, 5.281, 5.108, 5.092] |

### 1.2 配对方向核对（vs base，同窗口交错 5 轮）

| arm | 中位 Δ | 更快轮数 | 更慢轮数 | 配对明细（该轮候选 − base，µs） |
|---|---:|---:|---:|---|
| p1 (`zh=16`) | **+1.14%**（变慢） | 1/5 | 4/5 | +0.005, −0.006, +0.096, +0.390, +0.035 |
| off8 (零区卸载 `zh=8`) | **−2.32%** | **5/5** | 0/5 | −0.024, −0.118, −0.171, −0.180, −0.034 |
| off16 (零区卸载 `zh=16`) | **−2.75%** | **4/5** | 1/5 | −0.220, −0.140, −0.032, −0.180, +0.228 |
| ctrl (同码对照) | +0.33% | 2/5 | 3/5 | +0.204, −0.033, +0.199, +0.024, −0.022 |

### 1.3 噪声带结论

- 同码对照 ctrl 与 base 生成码逐字节相同：中位 +0.33%，但单轮有 +0.204 µs（+4.0%）与 +0.199 µs（+3.9%）离群；因此 780m 的**中位级噪声约 ±1%**，**单轮噪声可达 ±4%**。
- off8 为 5/5 配对更快（−2.32%），off16 为 4/5 配对更快（−2.75%）：方向真实，但都**未过 3% 门**（也未到 5% 采纳门）。
- P1 本轮 +1.14%（1/5 更快），与 perf15 的 −1.22%（2/3 更快）方向相反，属于 ~±1% 噪声带的窗口差异。
- 按裁决规则：offload 最好中位 **4.951 µs**，>4.8 µs 且改善 <3% → **关闭 780m 这条线；不做 2p7b；接受约 86% 收尾**。

---

## 2. `profiles/` 中 pipe 时间汇总（`wl1_probes16`，5 轮中位，µs）

来自 `pipe_summary.py profiles/wl1_probes16.json --panels 16`，完整输出见 `logs/pipe_summary_r0.txt`。按 `PipeUtilization.csv` 的 `block_id` 切分：`block_id < 16` 为主块、`block_id >= 16` 为 helper 块（5 轮取中位）。

### 2.1 主块（bid < 16）

| 指标 | base | p1 | off8 | off16 | ctrl |
|---|---:|---:|---:|---:|---:|
| aic mean / max | 3.474 / 3.903 | 3.519 / 3.984 | 3.451 / 4.033 | 3.535 / 4.007 | 3.498 / 3.944 |
| aic_mte2 mean / max | 2.068 / 2.358 | 2.108 / 2.323 | **1.564 / 1.881** | **1.640 / 1.928** | 2.095 / 2.373 |
| aic_fix mean / max | 0.904 / 0.972 | 0.905 / 1.045 | 0.882 / 0.935 | 0.897 / 0.955 | 0.895 / 0.945 |
| aic_mte1 mean / max | 0.835 / 0.872 | 0.833 / 0.868 | 0.860 / 0.893 | 0.855 / 0.882 | 0.834 / 0.876 |
| cube mean / max | 0.776 / 0.776 | 0.776 / 0.776 | 0.776 / 0.776 | 0.776 / 0.776 | 0.776 / 0.776 |
| aiv mean / max | 3.922 / 4.354 | 3.961 / 4.441 | 3.694 / 4.289 | 3.719 / 4.220 | 3.947 / 4.413 |
| aiv_vec mean / max | 0.487 / 0.487 | 0.528 / 0.528 | **0.310 / 0.310** | **0.310 / 0.310** | 0.487 / 0.487 |
| aiv_scalar mean / max | 0.636 / 1.144 | 0.662 / 1.166 | **0.847 / 1.478** | **0.824 / 1.607** | 0.628 / 1.125 |
| aiv_mte3 mean / max | 1.136 / 1.212 | 1.152 / 1.227 | **0.855 / 0.907** | **0.861 / 0.932** | 1.135 / 1.205 |

### 2.2 helper 块（bid ≥ 16；仅 offload 两臂有）

| 指标 | off8 | off16 |
|---|---:|---:|
| aic mean / max | 0.855 / 1.239 | 0.856 / 1.251 |
| aic_mte2 mean / max | 0.002 / 0.002 | 0.002 / 0.002 |
| aic_fix mean / max | 0.002 / 0.002 | 0.002 / 0.002 |
| aic_mte1 mean / max | 0.002 / 0.002 | 0.002 / 0.002 |
| cube mean / max | 0.000 / 0.000 | 0.000 / 0.000 |
| aiv mean / max | 1.253 / **1.826** | 1.288 / **1.944** |
| aiv_vec mean / max | 0.116 / 0.116 | 0.147 / 0.147 |
| aiv_scalar mean / max | 0.505 / 0.987 | 0.443 / 0.932 |
| aiv_mte3 mean / max | 0.565 / 0.886 | 0.573 / 0.889 |

### 2.3 机制判读

- **符合预期**：主块 `aiv_mte3 1.136→0.855/0.861`（−25%）、`aiv_vec 0.487→0.310`（−36%）、`aic_mte2 2.068→1.564/1.640` 均降；helper 块 `aiv max` 1.826/1.944 均**小于**主块 `aiv max 4.289/4.220`（满足“helper aiv max 不能超过主块”）。
- **与预期不符**：主块 `aiv_scalar 0.636→0.847/0.824`（+30%，max 1.144→1.478/1.607）上升（helper/分支调度与 `bid < panels` 条件相关），抵消部分零写回收益。
- 复算口径：整体 wall 中位改善 −2.32% / −2.75%，主块 aiv mean 改善 −5.8% / −5.2%，主块 aiv max 仅 −1.5% / −3.1%（4/5 轮均值与最大值不齐），说明尾块与 scalar 抵消了大部分零写回收益。

---

## 3. `codegen_check.py` 输出（四路径生成码 sha 与计数）

来源：`profiles/codegen/r0/report.json`（`base` / `p1` / `off8` / `off16` / `ctrl`；编译日志 `logs/codegen_r0.log`）。

### 3.1 四路径生成码 sha（完整 64 位）

| arm | row_panel（780m, panels=16） | row_panel_small（panels=2） | persistent（grouped） | half_panel（2p7b） |
|---|---|---|---|---|
| base | `53d4d7107d2cead5f52b3c82bc4fe3a4a856d57a2eff765b76475606e8feb61d` | 同 base row_panel | `636251fc29a62e37386bd48309897402d81db295053537bbd577d115cd3978fe` | `bd0b7d35aca2ae5bc84a3ad33404d88c245760dfc596631e40c4747d10aa4e46` |
| p1 | `7b947c06dc9ec5987c17601ac1499d8d6a6c23514409e90e6be456b70f4a7108` | `7b947c06dc9ec5987c17601ac1499d8d6a6c23514409e90e6be456b70f4a7108` | `636251fc29a62e37386bd48309897402d81db295053537bbd577d115cd3978fe` | `bd0b7d35aca2ae5bc84a3ad33404d88c245760dfc596631e40c4747d10aa4e46` |
| off8 | `2cac72ea82f335dfe55bc352aedfd03ac85170ffef57b9a5b3b24138d826a2b1` | `53d4d7107d2cead5f52b3c82bc4fe3a4a856d57a2eff765b76475606e8feb61d` | `636251fc29a62e37386bd48309897402d81db295053537bbd577d115cd3978fe` | `bd0b7d35aca2ae5bc84a3ad33404d88c245760dfc596631e40c4747d10aa4e46` |
| off16 | `4cb1f40d41d5cb6f345ccd2e9935786dc5a623ec41bd0b9547ed4f2ce794af19` | `53d4d7107d2cead5f52b3c82bc4fe3a4a856d57a2eff765b76475606e8feb61d` | `636251fc29a62e37386bd48309897402d81db295053537bbd577d115cd3978fe` | `bd0b7d35aca2ae5bc84a3ad33404d88c245760dfc596631e40c4747d10aa4e46` |
| ctrl | `53d4d7107d2cead5f52b3c82bc4fe3a4a856d57a2eff765b76475606e8feb61d` | 同 base row_panel | `636251fc29a62e37386bd48309897402d81db295053537bbd577d115cd3978fe` | `bd0b7d35aca2ae5bc84a3ad33404d88c245760dfc596631e40c4747d10aa4e46` |

### 3.2 changed / unchanged 对照

```
p1   : changed=['row_panel', 'row_panel_small']  unchanged=['persistent', 'half_panel']
off8 : changed=['row_panel']                     unchanged=['row_panel_small', 'persistent', 'half_panel']
off16: changed=['row_panel']                     unchanged=['row_panel_small', 'persistent', 'half_panel']
ctrl : changed=[]                                unchanged=['row_panel', 'row_panel_small', 'persistent', 'half_panel']
```

- 门控纪律验证：`row_panel_small`（panels=2，gate 外）对 off8/off16 与 base 逐字节相同；`persistent`、`half_panel` 对全部臂与 base 逐字节相同；`ctrl` 全同（同码噪声对照）。

### 3.3 各候选关键指标（row_panel 780m 几何；其余路径同 base）

| arm | chars | sync_notify/wait | intra_arrive/wait | intra_id_max | asc_lock | gm2l1_calls | ub2gm | simt | simd | event_id_max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 66431 | 35/35 | 10/8 | 21 | 0 | 4 | 7 | 9 | 661 | 6 |
| p1 | 66604 | 35/35 | 10/8 | 21 | 0 | 4 | 7 | 9 | 661 | 6 |
| off8 | 67549 | **32/32** | 10/8 | 21 | 0 | 4 | 7 | **6** | 661 | 6 |
| off16 | 67637 | **32/32** | 10/8 | 21 | 0 | 4 | 7 | **6** | 661 | 6 |
| ctrl | 66431 | 35/35 | 10/8 | 21 | 0 | 4 | 7 | 9 | 661 | 6 |

- persistent（所有臂不变）：chars=71268，sync 59/59，intra 14/16，idmax=23，asc_lock=0，gm2l1_calls=4，ub2gm=7，simt=9，simd=661，event_id_max=6。
- half_panel（所有臂不变）：chars=210640，sync 82/82，intra 29/28，idmax=31，asc_lock=54，gm2l1_calls=11，ub2gm=19，simt=27，simd=1651，event_id_max=7。
- 编译告警：`logs/codegen_r0.log` 中存在与基线同类的 intra-core flag high-water 告警（FIX_M 10 / MTE1_M 12 / MTE2_MTE1 11 / M_FIX 16 / M_MTE1 10 / V_MTE3 16，均超过 dav-3510 limit 8），**无 cross-core flag 分配错误**。
- 精度门：`offload_zh8`、`offload_zh16` 的 `--level all` 均通过（L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`[PRECISION_PASS] max_diff=0.125`；日志 `logs/offload_zh8_level_all.log`、`logs/offload_zh16_level_all.log`）。

---

## 4. bench 协议参数与生产新口径复测

### 4.1 本次 bench 协议参数（`wl1_probes16`）

| 项 | 值 |
|---|---|
| 命令 | `bench.py --task-dir .../ssd_chunk_coupling_perf16 --tag wl1_probes16 --workloads mamba2-780m-float16 --arms base=deployed_baseline.py p1=p1_row_zh16.py off8=offload_zh8.py off16=offload_zh16.py ctrl=control_same_code.py --rounds 5 --json profiles/wl1_probes16.json` |
| arms / rounds | 5 arms × 5 rounds 同窗口交错（arm 顺序 `((r + wi) + i) % n_arms` 轮转）；共 25 captures |
| 每次 capture | `calls=1`；子进程 `torch.npu.set_device(0)` → load 候选模块 → `torch.load(args.pt)` → NPU → `synchronize` → `fn(*args)` 1 次 → `synchronize` |
| profiler | `msopprof --output=<dir> --launch-count=1 --warm-up=0 --aic-metrics=BasicInfo,PipeUtilization,ArithmeticUtilization,Memory,MemoryUB,MemoryL0,L2Cache,ResourceConflictRatio --kernel-name=main python run.py` |
| 指标 | `OpBasicInfo.csv` 的 `Task Duration(us)`；25 个 capture 全部 `Block Dim` = 16（base/p1/ctrl 各 5）或 28（off8/off16 各 5） |
| 预热 | 窗口内 `--warm-up=0`；窗口外 bench.py 对每个 (arm, workload) 预加载/编译/一次真实 NPU launch + synchronize |
| 频率 | 未显式锁频；25 行 `OpBasicInfo.csv` 全部 `Current Freq = Rated Freq = 1650` |
| 环境 | Ascend950PR_9579，28 Cube / 56 Vector，CANN 9.2.1，TileLang ascend 0.1.15 |

### 4.2 生产新口径复测（`profiles/prod_protocol.json`）

协议：`prod_protocol_bench.py --arms base=deployed_baseline.py --workloads all --rounds 3 --launch-count 10 --warm-up 5`；
探测命令通过 `adapter.benchmark_profiler_args("main", out, 10, 5)`：
`msopprof --output=<dir> --launch-count=10 --warm-up=5 --kernel-name=main --aic-metrics=Roofline python run.py`；
子脚本先 warm-up 5 次、再测 10 次；每个 capture 取 adapter 读到的 10 个 native samples 的**中位**（与 `tileops/benchmark/msprof.py` 相同：排序取 `durations_us[len//2]`）；3 轮 capture 再取中位。样本数每 capture 均为 10。

**3 轮汇总**

| workload | 3 轮 capture 中位 (µs) | 3 轮中位 (µs) | 相对 perf13 生产 3 次中位 |
|---|---:|---:|---|
| mamba2-780m-float16 | 5.201 / 5.163 / 5.181 | **5.181** | perf13 5.143 → **+0.74%** |
| mamba2-2p7b-bfloat16 | 6.981 / 7.226 / 7.049 | **7.049** | perf13 7.336 → **−3.91%** |
| mamba2-grouped-prefill-float16 | 35.834 / 34.941 / 35.356 | **35.356** | perf13 35.192 → **+0.47%** |

**每轮原始 10 samples（已排序，µs；可复算中位与相对口径）**

| workload | round | 10 native samples (µs) | 中位 | min / max |
|---|---:|---|---:|---|
| 780m | 0 | 5.098, 5.147, 5.159, 5.160, 5.191, 5.201, 5.223, 5.251, 5.316, 5.441 | 5.201 | 5.098 / 5.441 |
| 780m | 1 | 4.997, 5.013, 5.081, 5.128, 5.155, 5.163, 5.171, 5.198, 5.215, 5.234 | 5.163 | 4.997 / 5.234 |
| 780m | 2 | 5.005, 5.023, 5.093, 5.165, 5.179, 5.181, 5.230, 5.280, 5.282, 5.289 | 5.181 | 5.005 / 5.289 |
| 2p7b | 0 | 6.694, 6.713, 6.791, 6.869, 6.922, 6.981, 7.057, 7.112, 7.122, 7.215 | 6.981 | 6.694 / 7.215 |
| 2p7b | 1 | 6.908, 6.979, 7.000, 7.049, 7.109, 7.226, 7.486, 7.497, 7.509, 7.553 | 7.226 | 6.908 / 7.553 |
| 2p7b | 2 | 6.627, 6.631, 6.738, 6.792, 6.802, 7.049, 7.275, 7.376, 7.433, 7.476 | 7.049 | 6.627 / 7.476 |
| grouped | 0 | 34.183, 34.724, 35.480, 35.644, 35.767, 35.834, 35.926, 36.055, 37.878, 39.808 | 35.834 | 34.183 / 39.808 |
| grouped | 1 | 34.246, 34.644, 34.662, 34.856, 34.921, 34.941, 35.113, 35.211, 35.721, 36.272 | 34.941 | 34.246 / 36.272 |
| grouped | 2 | 34.615, 34.892, 34.922, 34.980, 35.274, 35.356, 35.560, 36.693, 36.772, 39.347 | 35.356 | 34.615 / 39.347 |

**衍生口径（nominal 1.6 TB/s 下 MBU 估算）**：780m 50.6%、2p7b 74.4%、grouped 133.5%（2.136 TB/s）。
**与 perf15 同口径（launch-count=1 / warm-up=0）窗口 base 对照**：780m 5.091→5.181（+1.77%）、2p7b 7.103→7.049（−0.76%）、grouped 34.517→35.356（+2.43%）——生产新口径与单发口径差异量级与窗口噪声一致，最终版本仍为 `256677b3…`，无新增候选被采纳。
