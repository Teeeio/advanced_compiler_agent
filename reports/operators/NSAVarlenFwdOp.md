# NSAVarlenFwdOp

[项目进度](../README.md) · [提交材料 239aef85](https://github.com/Teeeio/advanced_compiler_agent/tree/239aef857e474ab9e3a27876f7f52196fb26096d/operators/NSAVarlenFwdOp/submission) · 2026-12-29

[![NSAVarlenFwdOp · MBU 与用例覆盖](../versions/NSAVarlenFwdOp/239aef857e474ab9e3a27876f7f52196fb26096d.svg)](../versions/NSAVarlenFwdOp/239aef857e474ab9e3a27876f7f52196fb26096d.svg)

**自动摘录**　本轮　默认链：4x2k→ascend-v20（仅 sel=1 的 task 级 T.Pipelined，4… · 下一步　1) 4x2k 已 1.55×（0.2141→0.1383ms）；余 3 例仍 v17（pair 环…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 4 例，正确性通过 4 例。

**平均 MBU 11.201%**，距 50% 目标还差 38.799 个百分点。

已测 4 例中，0 例的 MBU 达到 50%。最低的两例依次为 `prefill-2x4k-float16`（7.813%）、`prefill-noncausal-2x4k-float16`（7.965%）。

**下一步**　1) 4x2k 已 1.55×（0.2141→0.1383ms）；余 3 例仍 v17（pair 环 2/2/4 pair/task，task 边界排空），下一步把 task 环也流水（外层 T.Pipelined 或跨 task 预取，预计 1.2–1.5×，均值 ~14–17%）或 v13 block-major（M=128、倒排索引、修竞态）。2) AI 29.8–112.1 < 脊线 236.5，50% 仍差 4.5×。3) 保持 S3 active。4) 公共 PR 带 9 个 candidate 文件（新增 v20、v17 import v20）+ 共享 init v17 门 + nsa_common ftz_true。

**提交说明**　默认链：4x2k→ascend-v20（仅 sel=1 的 task 级 T.Pipelined，4 阶段：q+gather/QK/softmax+PV/normalize+store），其余 3 例→ascend-v17。v20 与 v17 逐位相同（torch.equal=True），A/B/A 0.2155/0.1389/0.2160ms（1.55×）。官方 3/15/1GiB 两轮，采用 r2：4/4 verify、source_changed=false，均值 MBU 11.2009%/MFU 3.2975%（目标 50，差 38.80pp）；r1 11.1102%。逐例 MBU：4x2k 16.1340/2x4k 7.8129/noncausal 7.9645/ragged 12.8921%。r2 有 1 个 1.82× 离群样本（未删）。

[本路线历史最佳 11.201%](https://github.com/Teeeio/advanced_compiler_agent/commit/239aef857e474ab9e3a27876f7f52196fb26096d)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 4/4 · MBU 11.201%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-2x4k-float16` | block_counts 8192×1 int32 · block_indices 8192×1×4 int32 · block_size=32 · is_causal=True · k 8192×1×64 float16 · o_slc 8192×16×64 float16 · offsets 3 int32 · q 8192×16×64 float16 · scale=0.1 · token_indices 8192×2 int32 · v 8192×1×64 float16 | 0.001953 | tileops | 286.528 | 7.813% | -42.187 |
| `prefill-4x2k-float16` | block_counts 8192×1 int32 · block_indices 8192×1×1 int32 · block_size=32 · is_causal=True · k 8192×1×64 float16 · o_slc 8192×16×64 float16 · offsets 5 int32 · q 8192×16×64 float16 · scale=0.1 · token_indices 8192×2 int32 · v 8192×1×64 float16 | 0.001953 | tileops | 138.340 | 16.134% | -33.866 |
| `prefill-noncausal-2x4k-float16` | block_counts 8190×1 int32 · block_indices 8190×1×4 int32 · block_size=32 · is_causal=False · k 8190×1×64 float16 · o_slc 8190×16×64 float16 · offsets 3 int32 · q 8190×16×64 float16 · scale=0.1 · token_indices 8190×2 int32 · v 8190×1×64 float16 | 0.0009766 | tileops | 281.246 | 7.965% | -42.035 |
| `prefill-ragged-bfloat16` | block_counts 1024×2 int32 · block_indices 1024×2×8 int32 · block_size=32 · is_causal=True · k 1024×2×128 bfloat16 · o_slc 1024×32×128 bfloat16 · offsets 3 int32 · q 1024×32×128 bfloat16 · scale=0.08838834764831845 · token_indices 1024×2 int32 · v 1024×2×128 bfloat16 | 0.01562 | tileops | 86.753 | 12.892% | -37.108 |

## 提交者的分析与经验

### NSAVarlenFwdOp — S3 optimization（2026-12-29 第三轮更新，卡 5，fanfangfei）

### 2026-12-29 第三轮：sel=1 的 task 级软件流水（v20）

**改动（仅 candidate 内，不新增共享改动）**

- 新增 `candidate/kernels/ascend/attention/nsa_varlen_v20.py` = v17 拷贝 + 仅
  `selected_blocks == 1`（4x2k）的 task 级软件流水；`nsa_varlen_v17.py` 尾部在注册后
  `import nsa_varlen_v20`，v20 的 `preferred_over` 含 `ascend-v17`，但 `refusal` 只接受
  `selected_blocks == 1`，另外 3 例仍由 v17 服务。`TILEOPS_NSA_V20=0` 回退 v17。
- v20 内：把 v17 的 `T.serial(1)` pair 环摊平进 task 体，外层
  `T.Pipelined(steps, num_stages=4, annotations={"enable_offset": True})`；stage 0 标量 +
  q GM→L1→L0 + gather k/v GM→UB(零填充)→L1，stage 1 k/v L1→L0 + QK gemm，stage 2
  scores drain + softmax VF + probabilities→L1→L0 + PV gemm + value drain，stage 3
  normalize VF + output store。跨 stage 缓冲 2 版本：`q_l0 / k_l1 / v_l1 / v_l0 /
  scores_l0c / value_tile / block_sum`；`v_l0` 若 1 版本，WAR 与 MTE1 源序冲突导致 z3 调度
  infeasible。loop-carried `seen_epoch` 换成 per-task 条件（`selected>0 and block0>=0 and
  start0<limit`），无块 task 仍 zero-result 写回，与 v17 逐位一致。
- 对照 v17：4x2k `torch.equal=True`（max_abs=0）；A/B/A（同窗、整算子 ffts、5 reps、
  read-flush、独立 cache、routed 打印）A1 0.2155 / B **0.1389** / A2 0.2160 ms
  （1.55×，MBU 10.52→16.32%），数据 `work/perf/out/ab-nsa20-taskpipe-1229/`。

**官方两轮（冻结快照 `work/submit/nsa20-snap`，卡 5，3/15/1GiB，`development-only-unlocked`）**

| run | verify | source_changed | 均值 MBU | MFU | 说明 |
|---|---|---|---:|---:|---|
| `nsavarlen-20261229-card5-v20-r1` | 4/4 | false | 11.1102% | 3.2658% | noncausal 有 1 个 >2×median 样本；load ~165 |
| `nsavarlen-20261229-card5-v20-r2`（采用） | 4/4 | false | **11.2009%** | **3.2975%** | 2x4k 1.82×、noncausal 1.67× 各 1 个样本（均 <2×）；load ~120–170 |

采用 r2 逐例：`prefill-4x2k-float16` 0.138340 ms / MBU 16.1340% / MFU 2.0346%
（上一轮 0.214122 ms / 10.4238%）；`prefill-2x4k-float16` 0.286528 ms / 7.8129%；
`prefill-noncausal-2x4k-float16` 0.281246 ms / 7.9645%；`prefill-ragged-bfloat16`
0.086753 ms / 12.8921%。每例 `checked/total=1/1`，fp16 max_abs_err ≤0.001953125、
bf16 0.015625。r2 的 2x4k/noncausal 均值被 1 个 1.67–1.82×median 样本抬高（median 口径
MBU 8.2443 / 8.3175%），官方口径不删样本。
candidate 9 文件、`candidate_sha256=22e7fef39f1fdf36dbdc6bf29416fd320d865a7892af3eff404e656dde518e32`，
`results_sha256=2f026747e4385cd6873bfb4f1be221e7ed0b6955fdebdc220bdb7a44cb3cb246`。
注意：v20 只改 sel=1；2x4k/noncausal/ragged 仍是 v17 的 pair 环（2/2/4 pair/task，task 边界
每次排空）。50% 目标仍差 4.5×，本轮为 S3 内部优化，不改变 stage/status。

---

以下为 2026-12-27 轮记录（历史，数字为当轮结果）。

### NSAVarlenFwdOp — S3 optimization 收尾（2026-12-27，卡 5，fanfangfei）

> 本轮未改 `TileOPs-ascend950/src`，只把工作树默认链固化进 candidate 并按官方口径实测。

### 优化原理

**默认链与 dispatch（实测 import 追踪 + 只读探针）**

- `tileops.kernels.ascend` 的 import 闭包在 NSA 上加载 6 个 ascend 镜像：`nsa_varlen_unified`、`nsa_varlen_v3`、`nsa_varlen_v5`、`nsa_varlen_v8`、`nsa_varlen_v12`、`nsa_varlen_v17`；`nsa_varlen_v14/v15/v16/v2/v4/v6/v7/v13/p17` 未被 import（`NSA_V13`/`NSA_V7` 门默认 0，`NSA_P17` 默认 0）。前端 `ops/attention/nsa.py` 与 `kernels/attention/nsa/varlen.py`、共享 `nsa_common.py` 也在 import 链上。
- 默认门（shell 未 export 时）：共享 `kernels/ascend/__init__.py` setdefault `TILEOPS_NSA_CHUNK2=1`、`TILEOPS_NSA_FP16LC=1` 后 import `nsa_varlen_v17`；`nsa_varlen_unified.py` 内 `NSA_V3/V5/V8/V12=1` 依次 import v3/v5/v8/v12；v17 的 `preferred_over={ascend, ascend-v3, ascend-v5, ascend-v8, ascend-v12}` 覆盖前面全部 key。卡 5 只读探针 `op.key_for("nsa_fwd_varlen_kernel", NSACall(...))` 4 例全为 `ascend-v17`；官方 run 日志也打印 `[routed] AscendNSAFwdVarlenV17Kernel grid_mult=1 trim=True half=False abl=0 chunk2=True fp16lc=True fp16lc_margin=8.0`。

**逐层优化（源码注释与旧优化日志，均为本轮默认链内容）**

- **v3**：P@V 留在 L0C 累积，而不是每个 selected block 都 drain 到 UB；unified 注释称 ragged bf16 上 1.48×。v3 docstring 记每个 `(task, selected block)` pair 约 474 ns（782 cycles）跨单元握手，ragged bf16 有 7873 个 pair；字节数与指令数不是墙（五次 ablation，见源码引用的 note-about §4）。
- **v5**：一次流水迭代消费两个 selected block（64-key 的一乘 QK + 一乘 P@V），把 pair 迭代 7873→3936；注释记同窗口 A/B/A 0.1070/**0.0990**/0.1065 ms（1.08×，MFU 5.46%）。
- **v8**：task 的 epilogue（L0C drain + normalize + output store）放进下一个 task 的 pair 流水（stage 2），与下一 task 的 gather 重叠；0.0897→0.0880 ms（1.9%，bit-exact）。
- **v12**：causal TRIM（在 causal 边界截断 pair 循环，删可证明 dead 的迭代）+ STAGES=4；相对 v8 bit-exact（`torch.equal=True`、31 passed），0.0857 ms（-2.3%）。
- **v17**（当前默认）：v12 拷贝 + 两个默认门。`TILEOPS_NSA_CHUNK2=1`：`selected_blocks==1` 只存两个有效 16-wide 概率块（其余列在 kernel 起始清零一次），bit-exact，单独使 4x2k 10.00→10.51%；`TILEOPS_NSA_FP16LC=1`：fp16 `selected_blocks>1` 走 L0C 累积 + frozen reference margin 8 + 延迟 epilogue，1 fp16 ulp（注释称用户已批准），使 2x4k 7.56→8.39%、noncausal 7.57→8.41%，4 例算术均值 MBU 9.65→10.07%。
- 共享 `nsa_common.py` 的 `normalize_cast_rows` 把 `vdiv` 从 `precision="exact"` 改为 `"ftz_true"`（硬件 SFU）；旧优化日志记它是最大一笔，0.0996→0.0893 ms。旧归档合计 0.1581→0.0867 ms、MFU 3.42%→6.24%。本轮沿用这些默认改动，未新增 kernel 改动。

**本轮工作**：固化工作树默认链为 8 文件 candidate（multi-file sha `fed344fba42ffa383f8f76b70169540b3432b45bf14799b3d7aa0f3b9358f2f9`）；共享 `kernels/ascend/__init__.py`、`kernels/ascend/attention/__init__.py`、`kernels/attention/__init__.py`、`nsa_common.py`，以及被 attention `__init__` 顺带加载但属别的算子的 `nsa_compressed_varlen.py`/`nsa_topk_varlen.py` 不入 candidate，sha 记 `environment.json.implementation_modules`（14 条）。

### 实测结果

- 环境/协议：suanzi 卡 5（`ASCEND_RT_VISIBLE_DEVICES=5`），venv py3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 / tilelang 0.1.15 / CANN 9.2.0 / driver 26.2.rc1；官方 `workloads.numerics.verify` + `benchmarks.ascend.timing.ProfilerTimer`（WARMUP=3、REPEATS=15、1 GiB flush、mean device busy union）；site guard 换桩、无 clock lock，protocol=`development-only-unlocked`。官方容差：fp16 rtol=atol=1e-3，bf16 rtol=atol=1.6e-2。
- 两轮完整运行（`work/submit/runs/nsavarlen-20261227-card5-r1`、`-r2`，各自原始 `results.jsonl` 保留）：r1 均值 **MBU 9.9682% / MFU 3.1768%**，r2 **9.9781% / 3.1820%**；两轮 4/4 measured、0 failed、`source_changed=false`。**采用 r1**（样本最不离散）。
- 采用 r1 逐例（每例 15 个样本全部保留，0 删除）：

| case_id | latency | MBU | MFU | max_abs_err | correctness |
|---|---|---|---|---|---|
| `prefill-4x2k-float16` | 0.214122 ms | 10.4238% | 1.3145% | 0.001953125 | 1/1 |
| `prefill-2x4k-float16` | 0.269929 ms | 8.2933% | 2.6394% | 0.001953125 | 1/1 |
| `prefill-noncausal-2x4k-float16` | 0.268560 ms | 8.3408% | 2.6789% | 0.0009765625 | 1/1 |
| `prefill-ragged-bfloat16` | 0.087275 ms | 12.8150% | 6.0745% | 0.015625 | 1/1 |

- 均值 **MBU 9.9682% / MFU 3.1768%**；目标 MBU 50，差 **40.03pp**；4/4 通过官方 verify（每例 `checked_outputs/total_outputs=1/1`）。
- 噪声：r1 每例 max/median 为 1.004/1.008/1.010/1.005（r2 为 1.012/1.005/1.007/1.008），无 >1.2× 样本；r2 与 r1 的均值差 ≤0.01pp MBU。
- 与历史口径：旧归档（`work/submit/team_5e65835/operators/NSAVarlenFwdOp`，2026-12-10，31 例，read-flush / 5 repeats，peak 371.4 TFLOPS / 1563.0 GB/s）**MBU 13.10% / MFU 6.24%**、latency 0.0867 ms、其 MANIFEST/README 记 target 50%、verdict failed。新仓是 **4 例固定配置** + 3/15/1 GiB（peak 378.4704 TFLOPS / 1.6 TB/s），**不能与旧 31 例均值直接比较**；旧申报备忘中的 90% 与归档/catalog 的 50% 不一致，本提交以新仓 `catalog.json` 的 50% 为准。可对齐的 ragged bf16：旧 0.0867 ms / 13.10% / 6.24%，本轮 0.087275 ms / 12.8150% / 6.0745%，基本一致；新 3 个 fp16 配置为 8.29–10.42% MBU，是 4 例均值被拉低的主因。源码注释记录的 4 例算术均值 10.070%（CHUNK2+FP16LC 后）与本轮 9.9682% 同档。
- 算术强度（FLOPs/declared_bytes）：`prefill-2x4k-float16` 75.28、`prefill-4x2k-float16` 29.83、`prefill-noncausal-2x4k-float16` 75.97、`prefill-ragged-bfloat16` 112.13；脊线 378.4704e12/1.6e12 = 236.5，四例全部远低于脊线。
- 自检：`check.py --seal` / 只读 / `--preview` 全过；preview 全文 `work/submit/check-preview-nsavarlen.txt`；`results_sha256=4a9810212fb4623b07f63648f428255d89374758de738b8719fd3fb95fd83f27`。

### 局限与回退

- **未达目标**：均值 MBU 9.9682% vs 50。若要均值达标，逐例所需加速比：`prefill-4x2k-float16` 4.80×（214.122→约 44.6 µs）、`prefill-2x4k-float16` 6.03×（269.929→约 44.8 µs）、`prefill-noncausal-2x4k-float16` 5.99×（268.560→约 44.8 µs）、`prefill-ragged-bfloat16` 3.90×（87.275→约 22.4 µs）。
- **卡点**：不是字节数或指令数，而是每个 `(task, selected block)` pair 的跨单元流水链（历史诊断 373 ns/pair、约 94 条 flag/pair；v3 注释 474 ns（782 cycles）/pair）。默认链已在 v3→v5→v8→v12→v17 逐层压缩 pair 数与 epilogue，但 pair 仍串行握手；同时四例 AI 29.8–112.1 全部 < 脊线 236.5，cube 本身跑不满。继续调 grid/trim 等（默认已开）收益有限，需要改流水结构或 pair 粒度。
- **正确性/精度**：4/4 通过官方 verify；fp16 `max_abs_err` 0.0009765625–0.001953125（容差 1e-3），bf16 0.015625（容差 1.6e-2），均在官方容差内。`TILEOPS_NSA_FP16LC` 是 1 fp16 ulp 近似（源码注释：需用户签核），非 bit-exact；`TILEOPS_NSA_CHUNK2` 与 v12/v8/v5/v3 为 bit-exact。
- **回退门**（shell 未 export 时默认开，可用于 A/B）：`TILEOPS_NSA_FP16LC=0` 关 fp16 L0C 累积路径（同时保留 `TILEOPS_NSA_CHUNK2=1` 时 v17 仍被 import，走 v17 的 chunk2 分支）；`TILEOPS_NSA_CHUNK2=0` 且 `TILEOPS_NSA_FP16LC=0` 则 v17 不 import，dispatch 回到 v12；`NSA_V12=0` → v8；`NSA_V8=0` → v5；`NSA_V5=0` → v3；`NSA_V3=0` 且两个 `TILEOPS_NSA_*` 门为 0 → unified base（`ascend` key）。
- **共享接线/PR**：工作树相对 HEAD 的 NSA 相关改动是 `nsa_varlen_unified.py` +64 行（v3/v5/v8/v12 import 门，M，已在 candidate）、`nsa_common.py` 2 行（vdiv ftz_true，M，不入 candidate）、`kernels/ascend/__init__.py` +824 行混合门（含 v17 默认门，M，不入 candidate）、`kernels/ascend/attention/__init__.py` +18 行（新增其他算子 kernel imports；NSA 的 unified import 在 HEAD 已有，M，不入 candidate）、`nsa_varlen_v3/v5/v8/v12/v17.py` 新增（??，在 candidate）；两个前端 `ops/attention/nsa.py` 与 `kernels/attention/nsa/varlen.py`、共享 `kernels/attention/__init__.py` HEAD 未改（前两个按相对路径放入了 candidate）。v17 的 import 门不在 candidate 内，单应用 candidate 需手工补共享 `kernels/ascend/__init__.py` 的门并 import `tileops.kernels.ascend`（见 `candidate/README.md`）。新仓无 `operators/NSAVarlenFwdOp/MANIFEST.yaml`，未补；以 `scripts/stages/cases.json` 为锚点。
- **协议限制**：`development-only-unlocked`（site guard 只服务 0 号卡、无 clock lock），不是 S4 的 locked 协议；跨机/跨频不做绝对比较。

### 下一步

- 继续压 pair 串行链：一次迭代从 2 个 selected block 提到 4 个（key_tile 128）或 block-major 分组，目标把 pair 迭代再减半；若只得到 v5 同量级的 1.1–1.5×，4 例均值仍远低于 50，需要算法/调度级重排（按 block 并行汇总、减少每 pair flag 数、跨 task 更深流水），不能只调参。
- 三个 fp16 配置（`prefill-2x4k-float16` 8.29%、`prefill-noncausal-2x4k-float16` 8.34%、`prefill-4x2k-float16` 10.42%）是主战场；分析它们为何低于 ragged 的 12.82%，再决定是否给 fp16 `selected_blocks>1` 做专用路径。
- 安静/锁频窗口复测，与旧 31 例 read-flush/5 repeats 数字做 A/B/A，并核对 4 例均值相对源码注释 10.070% 的偏移来源。
- 保持 S3 optimization / active（本轮均值 <50，不满足 S4 条件）；达到 4 例均值 ≥50 再转 `stage=candidate, status=review`。
- PR 由 lead 统一开：8 个 candidate 文件 + 共享 `kernels/ascend/__init__.py` 的 v17 门 + `nsa_common.py` 的 ftz_true 改动；`nsa_compressed_varlen.py`/`nsa_topk_varlen.py` 只记 sha。
