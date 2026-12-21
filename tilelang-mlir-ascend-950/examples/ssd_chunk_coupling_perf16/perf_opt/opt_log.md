# SSDChunkCouplingFwdOp — perf16：零区卸载（第一优先候选）

- 任务目录：`examples/ssd_chunk_coupling_perf16/perf_opt/`
- 冻结基线：`deployed_baseline.py` = 部署生效件副本，sha256 `256677b33fa1336f5651c1d0a958058acf8541846de331dceaeaf0e44e01949e`（部署件未改）
- 同码对照：`control_same_code.py` = `deployed_baseline.py` 字节级副本（生成码四路径与 base 完全相同，作为本窗口噪声带对照臂）
- 平台/口径：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡 28 Cube / 56 Vector；
  `msopprof --launch-count=1 --warm-up=0 --kernel-name=main`，`OpBasicInfo.csv` 的 `Task Duration(us)`；
  同窗口交错多臂，每臂 ≥5 轮取中位，保留原始 samples 与 raw profile。
- 裁决标准：同窗口中位改善 **≥5% 直接采纳候选**；**3%–5% 组合保留**；**<3% 说明零写回不在关键路径上，780m 这条线关掉，接受约 86% 收尾**。
- 同时检查 pipe：主块 `aiv_mte3/vec/scalar` 应下降，helper 块 `aiv max` 不能超过主块。

## 0. 候选设计与生成码核对（compile-only）

`make_probe_zero_offload.py` 从冻结基线生成两个候选：

| 臂 | 文件 | 差异 |
|---|---|---|
| base | `deployed_baseline.py` | 冻结基线，sha `256677b3…` |
| p1 | `p1_row_zh16.py` | perf15 的 P1（row-panel 局部 `zh=16`，−1.22%） |
| off8 | `offload_zh8.py` | 零区卸载，helper 零写回 `zh=8`（与 base 隔离零卸载本身） |
| off16 | `offload_zh16.py` | 零区卸载，helper 零写回 `zh=16`（组合） |
| ctrl | `control_same_code.py` | 与 base 字节相同（同码噪声对照） |

零区卸载结构（`TUNED_OFFLOAD_MIN_PANELS = 12`、`TUNED_OFFLOAD_MAX_PANELS = 27` 门控）：
- `grid` 16→28（门控内 `nb = 28`），`bid < panels` 为主块，`bid >= panels` 为 helper（`nh = 28 - panels` 个）；
- 主块：保留 row-panel 全部计算与 4 个角块掩码 epilogue，跳过三处严格上三角零写回：
  - 128×128 块 `(0,1)`（原 `zq` 循环）；
  - `(0, BL)` 对角带内的 64×64 `(0,1)` 子块（原 band0 `zc` 循环）；
  - `(BL, 2BL)` 对角带内的 64×64 `(0,1)` 子块（原 band1 `zc` 循环）；
- helper：按 `3*panels` 个零区任务 round-robin（`t = h + k*nh`，`pid=t//3`，`reg=t%3`），只做零填充 + `dual_copy` 到 GM，不读 C/B；
- 角块掩码里的零半边留在主块 epilogue，未改 `_corner_epilogue_simd`；
- 门控外（smoke panels=2、panels≤11、panels≥28）保持原实现。

### 0.1 生成码 sha（`profiles/codegen/r0/report.json`）

| arm | row_panel（780m，panels=16） | row_panel_small（panels=2） | persistent | half_panel |
|---|---|---|---|---|
| base | `53d4d7107d2c…` | `53d4d7107d2c…` | `636251fc29a6…` | `bd0b7d35aca2…` |
| p1 | `7b947c06dc9e…` | `7b947c06dc9e…` | `636251fc29a6…` | `bd0b7d35aca2…` |
| off8 | **`2cac72ea82f3…`** | `53d4d7107d2c…` | `636251fc29a6…` | `bd0b7d35aca2…` |
| off16 | **`4cb1f40d41d5…`** | `53d4d7107d2c…` | `636251fc29a6…` | `bd0b7d35aca2…` |
| ctrl | `53d4d7107d2c…` | `53d4d7107d2c…` | `636251fc29a6…` | `bd0b7d35aca2…` |

changed / unchanged 对照：

```
p1   : changed=['row_panel', 'row_panel_small'] (P1 的 zh=16 对所有 row_panel 几何生效)
off8 : changed=['row_panel']; unchanged=['row_panel_small', 'persistent', 'half_panel']
off16: changed=['row_panel']; unchanged=['row_panel_small', 'persistent', 'half_panel']
ctrl : changed=[] (四路径均与 base 相同)
```

offload 生成码计数（row_panel 780m 几何）：

| arm | chars | sync_notify/wait | intra_arrive/wait | intra_id_max | asc_lock | gm2l1_calls | ub2gm | simt | simd | event_id_max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 66431 | 35/35 | 10/8 | 21 | 0 | 4 | 7 | 9 | 661 | 6 |
| off8 | 67549 | 32/32 | 10/8 | 21 | 0 | 4 | 7 | 6 | 661 | 6 |
| off16 | 67637 | 32/32 | 10/8 | 21 | 0 | 4 | 7 | 6 | 661 | 6 |

说明：`simt` 静态计数 9→6（主块 3 个零填充 SimtVF 移出，helper 仅 2 个），`sync` 35→32 无跨核/flag 槽报错，无 high-water 新告警。

## 1. 精度门（`--level all`）

| 候选 | 结果 | 日志 |
|---|---|---|
| offload_zh8 | L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`[PRECISION_PASS] max_diff=0.125`，rc=0（218.5 s） | `logs/offload_zh8_level_all.log` |
| offload_zh16 | L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`[PRECISION_PASS] max_diff=0.125`，rc=0（12.3 s） | `logs/offload_zh16_level_all.log` |

注：P1（`p1_row_zh16.py`）与 perf15 的 P1 为同一文件、同一冻结基线，`--level all` 已通过（`examples/ssd_chunk_coupling_perf15/perf_opt/logs/probe1_level_all.log`），本轮不重复跑。

## 2. 780m 五臂同窗口测量（`profiles/wl1_probes16.json`，5 轮）

原始样本与 raw profile 目录见 `profiles/wl1_probes16.json`，stdout 见 `logs/wl1_probes16.stdout`。

| arm | 候选 | 原始 samples (µs) | 中位 (µs) | 相对 base | 配对更快 | 结论 |
|---|---|---|---:|---:|---:|---|
| base | `deployed_baseline.py`（sha `256677b3…`） | 5.106 / 5.091 / 5.082 / 5.084 / 5.114 | 5.091 | — | — | — |
| p1 | row-panel 局部 `zh=16` | 5.111 / 5.085 / 5.178 / 5.474 / 5.149 | 5.149 | +1.14%（变慢） | 1/5 | 本轮未复现 perf15 的 −1.22%，不采纳 |
| off8 | 零区卸载 helper `zh=8` | 5.082 / 4.973 / 4.911 / 4.904 / 5.080 | **4.973** | **−2.32%** | 5/5 | 未过 3% 门；<3% 分支 → 关 780m 线 |
| off16 | 零区卸载 helper `zh=16` | 4.886 / 4.951 / 5.050 / 4.904 / 5.342 | **4.951** | **−2.75%** | 4/5 | 未过 3% 门；<3% 分支 → 关 780m 线 |
| ctrl | 同码对照（与 base 字节相同） | 5.310 / 5.058 / 5.281 / 5.108 / 5.092 | 5.108 | +0.33% | 2/5 | 窗口噪声带对照 |

### 2.1 Pipe 分解（`pipe_summary.py --panels 16`，5 轮中位，µs）

| 指标 | base | p1 | off8 | off16 | ctrl |
|---|---:|---:|---:|---:|---:|
| main aic mean / max | 3.474 / 3.903 | 3.519 / 3.984 | 3.451 / 4.033 | 3.535 / 4.007 | 3.498 / 3.944 |
| main aic_mte2 mean / max | 2.068 / 2.358 | 2.108 / 2.323 | **1.564 / 1.881** | 1.640 / 1.928 | 2.095 / 2.373 |
| main aic_fix mean / max | 0.904 / 0.972 | 0.905 / 1.045 | 0.882 / 0.935 | 0.897 / 0.955 | 0.895 / 0.945 |
| main aic_mte1 mean / max | 0.835 / 0.872 | 0.833 / 0.868 | 0.860 / 0.893 | 0.855 / 0.882 | 0.834 / 0.876 |
| main cube mean | 0.776 | 0.776 | 0.776 | 0.776 | 0.776 |
| main aiv mean / max | 3.922 / 4.354 | 3.961 / 4.441 | 3.694 / 4.289 | 3.719 / 4.220 | 3.947 / 4.413 |
| main aiv_vec mean | 0.487 | 0.528 | **0.310** | **0.310** | 0.487 |
| main aiv_scalar mean / max | 0.636 / 1.144 | 0.662 / 1.166 | **0.847 / 1.478** | **0.824 / 1.607** | 0.628 / 1.125 |
| main aiv_mte3 mean / max | 1.136 / 1.212 | 1.152 / 1.227 | **0.855 / 0.907** | **0.861 / 0.932** | 1.135 / 1.205 |
| helper aic mean / max | — | — | 0.855 / 1.239 | 0.856 / 1.251 | — |
| helper aiv mean / max | — | — | 1.253 / **1.826** | 1.288 / **1.944** | — |
| helper aiv_vec mean | — | — | 0.116 | 0.147 | — |
| helper aiv_scalar mean / max | — | — | 0.505 / 0.987 | 0.443 / 0.932 | — |
| helper aiv_mte3 mean / max | — | — | 0.565 / 0.886 | 0.573 / 0.889 | — |

Pipe 判读：
- **符合预期**：主块 `aiv_mte3 1.136→0.855/0.861`（−25%）、`aiv_vec 0.487→0.310`（−36%）显著下降，`aic_mte2 2.068→1.564/1.640` 也下降；helper 块 `aiv max` 1.826/1.944 **远小于**主块 `aiv max` 4.289/4.220，满足“helper aiv max 不能超过主块”。
- **与预期不符**：主块 `aiv_scalar 0.636→0.847/0.824`（+30%，max 1.144→1.478/1.607）上升，抵消了部分零写回收益；这是 offload 主块未达到 3% 的原因之一（helper 分支/调度与 `bid<panels` 条件带来的标量开销）。
- **结论**：零写回确实在关键路径上有贡献（5/5、4/5 配对变快），但幅度只有 −2.32% / −2.75%，低于 3% 门限；按裁决规则属于“<3% 说明零写回不在关键路径上，780m 这条线就关掉，接受约 86% 收尾”。**off8/off16 均不采纳。**

## 3. 第二步决策

offload 最好中位为 **4.951 µs**，仍在用户给定的 **4.8 µs 之外**（且改善 <3%）。按规则：**90% 基本无望，2p7b 不再打**（不做异步插入流水 / 4 带），grouped 已停手，直接进入收尾验收。P16 这条线关闭。

## 4. 收尾（交付侧待办与口径）

本轮性能结论：零区卸载是唯一有正向方向但未达采纳门的候选（−2.32% / −2.75%，配对 5/5、4/5）；**不更新部署件**，最终生效件仍为 perf13 的 `256677b3…`。

按用户第三步，交付侧三项（性能无关）仍需在交付仓库处理：

1. **GPU parity 证据**：本机无 GPU，无法补齐 GPU 参考实现对照；需将豁免结论由“豁免达标（报告+持平）”改为“豁免待补（GPU parity 待补）”，或待有 GPU 机器补 3 次同口径对照后再定。涉及 `03-算子交付/SSDChunkCouplingFwdOp/验收报告.md`、`MANIFEST.yaml`（`verdict`/`precision` 标签）及由脚本生成的 `01-验收总览/验收总表.md`、`不达标汇总.md`（注意总览文件由 `04-一键验收/generate_report.py` 生成，应改 MANIFEST 后重跑脚本，不能手改）。
2. **优化件同步进 `TileOPs-ascend950`**：当前落点 `TileOPs-ascend950/src/tileops/kernels/ascend/mamba/chunks.py` 的 `AscendSSDChunkCouplingKernel` 仍是独立旧实现（`_contract` + `_causal_mask`），`SOURCE.md` 明确写着 perf_opt 版未替换；需将 perf13 生效件（`256677b3…`）同步/适配进该落点并跑 `TileOPs-ascend950/tests/ops/test_mamba.py`。
3. **验收报告口径修正**：`验收报告.md` 中 780m/grouped 的百分比分别混用了“相对某一轮前基线”与“相对 3 次中位”；应统一标注为单轮增量（并给出相对初始基线 12.643 / 22.910 / 171.060 µs 的累计增益）以及精度标签口径（PyTorch golden vs GPU 参考；精度标准要求 GPU 逐 case 比对，不能标 ✅ GPU）。
4. **生产新口径复测（已完成）**：`profiles/prod_protocol.json`（`prod_protocol_bench.py`，`--launch-count=10 --warm-up=5 --aic-metrics=Roofline`，每次 capture 的 10 个 native samples 取中位，3 轮再取中位），最终版本仍为 `256677b3…`：

| workload | 3 轮捕获中位 (µs) | 3 轮中位 (µs) | 对应 MBU / 说明 |
|---|---|---:|---|
| mamba2-780m-float16 | 5.201 / 5.163 / 5.181 | **5.181** | MBU ≈ 2.621/5.181 = 50.6% |
| mamba2-2p7b-bfloat16 | 6.981 / 7.226 / 7.049 | **7.049** | MBU ≈ (8,388,608/1.6e12)/7.049 = 74.4% |
| mamba2-grouped-prefill-float16 | 35.834 / 34.941 / 35.356 | **35.356** | MBU ≈ (75,497,472/1.6e12)/35.356 = 133.4%（2.135 TB/s） |

结论：生产新口径（launch-count=10 / warm-up=5）下 780m/2p7b/grouped 与 perf13 生产数值（5.143 / 7.336 / 35.192 µs）量级一致（±1–4% 窗口波动）；最终组合版=perf13 生效件 `256677b3…`，无新增候选被采纳。

