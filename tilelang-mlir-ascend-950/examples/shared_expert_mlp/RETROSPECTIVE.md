# RETROSPECTIVE — shared_expert_mlp (SharedExpertMLPFwdOp)

Append-only. One section per stage execution; history is never rewritten.

## Stage 5 (integrate) Retrospective — harness / 3 functions — 2026-11-23

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | `integrate_kernel.py::rewrite_wrapper_import` is not idempotent on an already-scaffolded wrapper: it replaces only the `from ._{extracted} import …` statement, so the scaffold's previous selection-block header + `# --- perf_opt` comment lines survive and the file ends up with a duplicated header and two `perf_opt` comment groups | `tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp.py` vs `shared_expert_mlp_kernel/history_version/shared_expert_mlp_s5_pre_attempt1.py` (diff shows the removed duplicate block) | in `rewrite_wrapper_import`, also strip a preceding `# --- baseline (Stage 3)` header and trailing `# --- perf_opt` comment lines before inserting the generated block | R |
| Integrate-flow | the Stage 0 wrapper scaffold hands `default_config`'s raw `block_m` / `block_k` and its own `_split_k` straight to the Stage 3 kernels, but those kernels' build-time preconditions (`block_m` multiple of 16 and ≤ geometry, split-K exact tiles with `m ≥ 16`, `block_k | k`) are not met by the GPU-parity defaults; every one of them surfaced as a Stage 5 failure | attempt 1 (`m ∈ {1,32}` vs `block_m=128`, `_split_k(T≤32)=4`) and attempt 2 (`k=7384`/`k=1020` vs `block_k=64`) in `shared_expert_mlp_kernel/integration_log.md#调试历史` | add to the add-npu-op S3/S4 checklist: "list each child kernel's build-time preconditions and confirm the wrapper's config/decompose satisfies them for every manifest row and every test row" | R |
| Info-source | the fact that `block_k` selection and K padding are the **host's** job existed only as a sentence inside `_gemm_basic_kernel_DESIGN.md` §5.4 rule 2, so it was invisible at integration time until the kernel raised | `examples/shared_expert_mlp/_gemm_basic_kernel/DESIGN.md` §5.4 rule 2 vs `integration_log.md#attempt 2` | make DESIGN.md §"host obligations" a required heading that the integrator can grep (one list of what the caller must guarantee: tiles, K divisibility, padding, split-K legality) | R |
| logging | the single-op report can never produce a *valid* msprof record for an op that decomposes into several TileLang children: the capture holds 2 distinct op names and the validity gate rejects it, so `status=partial` is structural, not a regression, for this whole op class | `reports/tileops/20261123_151607_469010_SharedExpertMLPFwdOp/run.json` (`invalid_profile_count=6`, reason "unfiltered capture contains 2 distinct ops", `captured_op_names=[gemm_basic_kernel, main_kernel]`); gate warning `S5-REPORT-BENCH` | document in the TileOPs README reporting section that decomposed ops need an op-level `msprof_kernel_name` or sum-based aggregation, and that `S5-REPORT-BENCH` is expected until then | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| Host-glue pattern for GEMM-decomposed ops on ascend: clamp the M tile to the geometry (`min(block_m, max(16, ceil16(m)))`), gate split-K on the kernels' exact-tile precondition with that *effective* tile, and pick `block_k` down a `64/32/16` ladder with zero-pad-K when nothing divides `k` | P | `tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp.py` (`_tile_m`, `_split_k`, `_k_tile`); failures it removed: `m=1 → split-K ValueError`, `k=7384/1020 → "k must be divisible by block_k"` | `tileops-report run --op SharedExpertMLPFwdOp --prof-mode msprof` (25/25 correctness incl. rows `t=1`, `t=32` split-K, `S=7384`, `S=1020`) | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library |
| Measured decode-band behaviour of the shared expert on Ascend950PR_9579: at `T=1` the whole expert chain is bandwidth bound — 227.48 us per-launch median, 3.485 TB/s effective, i.e. ~792 MB of weights streamed; at `T=32` the split-K rows reach ~101 TOps/s (bf16) | D | `reports/tileops/20261123_151607_469010_SharedExpertMLPFwdOp/run.json` `performance.cases[0,2,3,5]` | `TILEOPS_PROF_MODE=msprof pytest benchmarks/ops/bench_fused_moe.py -v -s` (rows kimi-k2-t1 / ds-v3-t32 / glm45-t32) | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 (28 cube, 56 vector) | bottleneck-patterns |
| msprof numbers for a multi-kernel op must be read per launch, not as a chain: the reporter's `latency_us` is the median over captured launches, so for the 4096 prefill it lands near the down GEMM (608.43 us) while the captured extremes are 46.59 us (activation) and 1222.91 us (gate/up GEMM, ~196 TOps/s) | D | same `run.json` `performance.cases[4].msprof` (`sample_count=3, min/max`) | as above (row ds-v3-t4096), compare `min/max_latency_us` against the reported `latency_us` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library |

### Transferable Lessons（可迁移教训）

- A migrated wrapper that decomposes one op into several TileLang children must translate **every** child's build-time precondition itself (M/N tile exactness, `block_k | k`, split-K slice legality); the CPU-side defaults copied from the GPU reference are prefill-shaped and will raise on the decode band (`T=1`, `T=32`) and on non-16-aligned widths.
- When a kernel refuses a K tail (`k % block_k != 0`), the migration-side answer is host work, not a kernel change: first walk a `64/32/16` tile ladder, and only if no lane divides `k` zero-pad the contraction — zeros are exact, so the padding changes tile geometry only.
- Split-K decisions must be made against the **effective** tile (`min(block_m, ceil16(m))`), and the very same split count must construct the reduce kernel; changing the split silently changes the GEMM's output shape (`[split_k, m, n]` fp32 vs `[m, n]` dtype).
- For a decomposed op, treat `benchmarks` output as per-launch kernel numbers until someone declares an op-level `msprof_kernel_name`: a `partial` report with `invalid_profile_count == case_count` and reason "2 distinct ops" is a reporting-attribution gap, not a performance defect.
- Before blaming the kernel for a failing case, check whether the failure is a validation-message contract in `tileops/ops/` or `tests/ops/`: two "rejects invalid tensor" parametrizations can be mutually contradictory (square shapes make it ambiguous which tensor is wrong), in which case only the Stage 0 owner can fix it and Stage 5 must report, not patch.

## Stage 4 (perf) Round 5 Retrospective — L2 store hint on down GEMM — 2026-12-28

任务目录：`examples/shared_expert_mlp_perf5/perf_opt/`（`opt_log.md`、`SharedExpertMLPFwdOp.py`、`cand_*.py`、`results/summaries/`、`experiments/`）。
交付件 sha256 `fd8f4bbd…`（基线/round 4 件 `547ff73b…`）；采纳改动 = `_gemm_nt_program` 两个
`T.copy(c0, C...)` 加 `l2_cache_ctrl="WBH_FV"`（仅 down GEMM 输出 store）。

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Perf-flow | 只按单变量扫描 L2 提示会把有效杠杆否掉：RoPE/Hadamard 是「load `NOTALLOC_KEEP` + store `WBH_FV` 成对才赢」；本算子则相反——权重/激活 `NOTALLOC_KEEP` 全部大幅回退（t512 +8.3%、t4096 +15.4%、aload +12~48%），只有 store `WBH_FV` 单独有效 | `results/summaries/{cand_wload_screen,cand_aload_screen,cand_store_down_t3}` | 在 pattern-library 的 perf 条目里写明：L2 提示按「读提示 / 写提示」两臂分别测、再测组合，不能默认成对套用 | D |
| Perf-flow | 跨时段测量的 ±0.3% 漂移足以混淆小收益（t3 跨会话读数为 1134.31/1041.53；同会话交替 A/B 3 轮×2 rep 为 1134.61/1041.95）；对 36–65 µs 小 case 噪声更大（glm45 5rep 36.63 vs 37.04） | `results/summaries/ab_*`、`results/final_snapshot.json` | Stage 4 skill 对小收益候选（<1%）要求同会话交替 A/B 且报告样本列表 | R |
| Perf-flow | `unit_flag_ctrl=3`（团队 DeltaNetFwd/GQA 经验）在本算子（多步 K 累加 + `clear_accum=(step==0)` + gate/up 双累加器）上直接触发设备错误 507014，profiling 解析失败 | `cand_uf.py` 运行日志（`logs/cand_uf_screen/` 当时工程内） | pattern-library 注明：`unit_flag_ctrl=3` 需配单步/单累加器 gemm 模式；多步累加 kernel 先做最小 probe 再上全量 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| **L2 写提示 `WBH_FV(8)` 只加在 down GEMM 的 fixpipe C store**：t4096 1051.13→1041.95（−0.87%，MFU 90.81→91.61%）、t512 1136.46→1134.61（−0.16%）、ds-t32-bf16 65.25→64.80（−0.69%）；gate/up `dual_copy` OUT 加提示无收益（1050.53）；glm45 +0.57% 轻微回退 | `examples/shared_expert_mlp_perf5/perf_opt/results/final_snapshot.json`、`results/summaries/ab_*` | `cd examples/shared_expert_mlp_perf5 && source perf_opt/env.sh && $PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/SharedExpertMLPFwdOp.py --workload ds-v3-t4096 --tag x --repeats 2` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | `.agents/skills/tilelang-op-optimize/references/pattern-library.md` |
| **L2 读提示 `NOTALLOC_KEEP` 在本类「A/W 多 tile 复用」GEMM 上回退**：权重 B/W 加提示 t512 +8.3%、t4096 +15.4%；激活 A 加提示 +12~48%（与 FusedMoE 的"A 必须留 L2"一致，但 FusedMoE 权重 B 提示在那边是单招收益——差异在权重是否跨 M tile 复用） | `results/summaries/{cand_wload_screen,cand_aload_screen}` | 同上（`--impl .../cand_wload.py`） | 同上 | `pattern-library.md`（perf 段：按权重复用度选读提示） |
| **验收口径「平均 MFU」两义**：compute 类 2 例算术平均 92.65→93.13%、验收主 case 94.49→94.65%，全 6 例算术平均 36.59→36.76%（roofline 上限 ~40.1%，4 个访存型 case 的 MFU 上限 0.42/13.41/13.41/13.35%）；报数必须写清用哪种平均 | `results/final_snapshot.json` `aggregates` | `python3 -c "import json;d=json.load(open('examples/shared_expert_mlp_perf5/perf_opt/results/final_snapshot.json'));print(d['aggregates'])"` | — | `docs/950pr-迁移优化总结报告.md` §1.3 / Stage 4 报告模板 |

### Transferable Lessons（可迁移教训）

- **L2 提示的「读/写」要按工作集建模**：写回 `WBH_FV` 的收益来自写流量被 L2 吸收（下游紧邻消费或大输出）；读 `NOTALLOC_KEEP` 只在「流式读一次、不复用」的输入上有效；A/W 被多 tile 反复读时关掉 L2 分配会把复用流量全部打到 HBM（本算子 t4096 权重被 `mt=16` 个 M tile 复用 → +15%）。
- **store 提示的位置要精确到 `T.copy` 对象**：只有 down GEMM 的大输出 C（`T.copy(c0, C...)` L0C→GM fixpipe）加 `WBH_FV` 有收益；gate/up `T.dual_copy(co, OUT)` 加同类提示无收益甚至变慢。
- **小数收益必须用同会话交替 A/B**：本轮关键数字均来自 3 轮×2 rep 交替采样（6 样本中位）；跨时段单臂 3 rep 会差 0.3%+。
- **团队经验要「实测筛选」而非「默认照搬」**：`NOTALLOC_KEEP`（RoPE/Hadamard/FusedMoE 的正收益）与 `unit_flag_ctrl=3`（DeltaNetFwd/GQA 的正收益）在本算子均被实测否决（前者大幅回退，后者设备错误 507014）；只有 `WBH_FV` store 提示生效。

## Stage 4 (perf) Round 6 Retrospective — decode down N-tile 单波填满（MBU 专项）— 2026-12-28

任务目录：`examples/shared_expert_mlp_perf6/perf_opt/`。交付件 sha256 `44625cdd…`（round5 件 `fd8f4bbd…`）。
采纳改动：新增 `_decode_down_bn(hidden_size)`，在 `_region_defaults` 的 decode 区设置 `cfg["down_bn"]`
（`ceil(n/bn) <= 28` 的最小 16 倍数；glm45-t32 hidden=5120 → `down_bn 256→192`，blocks 20→27；
ds-v3-t32 hidden=7168 仍 256；prefill/tiny 不变）。

**实测（同会话交替 A/B 3 轮×2 rep 中位，`base_r5` vs `cand_mbu`）**
- glm45-t32：37.106→**36.374 µs**（**−1.97%**，MBU 80.58→**82.20%**，MFU 10.77→10.98%）；down kernel 13.30→12.80 µs；
  先前 `down_bn=192` --config A/B：36.873→36.2225（−1.76%）。
- 其余 case 配置等价（生成程序一致）：t32-bf16 65.015 / t32-fp16 65.250 / kimi-t1 531.323 / t512 1135.010 / t4096 1041.563（3 rep 快照）。
- 汇总：MBU 受限 4 例平均 **86.564%**；compute 2 例平均 MFU 93.131%；主 case MFU 94.615%；
  全 6 例算术平均 MFU 36.757%、MBU 67.175%。精度 `--level all` 全过 `[PRECISION_PASS]`。
- **实测否决**：`cand_wload_dec`（仅 mt==1 权重 `NOTALLOC_KEEP`：t32-bf16 −1.32% 但 fp16 +0.23%、glm45 +0.09%、t1 0.00%，不一致）、
  `down_ns=2`（t32-bf16 64.27→65.23，+1.5% 回退）、`down_bk=256`/组合（glm45 无收益或变差）、kimi-t1 `block_k=256`（无收益）。

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| decode 区 down GEMM（`mt=1` 权重流式读）的 N-tile 应按 `ceil(n / 28)` 取最小 16 倍数填满单波：glm45-t32 20→27 blocks，down kernel 13.30→12.80 µs（整算子 −1.97%） | D | `examples/shared_expert_mlp_perf6/perf_opt/results/final_snapshot.json`、`results/summaries/{mbu2_cand_r1..3,abmbu_bn192_r1..3}` | `cd examples/shared_expert_mlp_perf6 && source perf_opt/env.sh && $PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/SharedExpertMLPFwdOp.py --workload glm45-t32 --tag x --repeats 2` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | `examples/shared_expert_mlp_perf6/perf_opt/opt_log.md` / pattern-library |
| 「仅 mt==1 的权重 `NOTALLOC_KEEP`」不足以在 decode/tiny 稳定抬 MBU：4 例交替 A/B 中仅 t32-bf16 −1.32%，其余三例 +0.2%~0；与 prefill 的大幅回退（+8~15%）合起来说明权重读提示不适用本算子——用另一条杠杆（N-tile 填核）才有确定收益 | D | `results/summaries/mbu_wload_dec_r*`、`mbu_base_r5_r*` | 同上（`--impl .../cand_wload_dec.py`） | 同上 | pattern-library perf 段 |
| kimi-t1（MBU 93.25%）与 t32（85.5%）已贴 HBM 屋顶 + 双 launch 地板：`block_k=256`、`down_ns=2` 均无收益或回退 ⇒ 剩余空间在结构（融合/减少 launch）而非参数 | D | `results/summaries/{cfg_mbu_t1_bk256,cfg_mbu_t32_bk256,abmbu_ns2_r*}` | — | — | 本 opt_log §6 限制 |

### Transferable Lessons（可迁移教训）

- **「高 MBU 但低」的 case 先看 block 数是否填满核心**：decode 区 down GEMM 的 `block_n=256` 对 hidden=5120 只有 20/28 核，按 `ceil(n/28)` 取 16 倍数 N tile 即可填到 27 核而不增波次（这是团队「尾波/核心对齐」在 decode 区的直接应用）。
- **规则必须 shape-generic**：规则写成 `_decode_down_bn(hidden_size)` 而非硬编码 glm45；对 hidden=7168 计算结果仍是 256，保证 ds-v3-t32 与 prefill/tiny 的生成程序逐字节不变。
- **MBU 专项里 L2 提示并非总是有效**：`NOTALLOC_KEEP` 在 decode/tiny（mt=1）虽语义上「流式读不再复用」合理，但实测仅一例略好、其余持平/略差，否决并留档；不要因为经验在别的算子上有效就默认采纳。

## Stage 4 (perf) Round 7 Retrospective — tiny 区 gate/up 尾波对齐 — 2026-12-28

任务目录：`examples/shared_expert_mlp_perf7/perf_opt/`。交付件 sha256 `278fbf48…`（round6 件 `44625cdd…`）。
采纳改动：`_region_defaults` tiny 区新增 `_tiny_gu_bn(2*ffn_size)` + `gu_ns=2`；kimi-k2-t1 → `block_n=448`
（tiles 144=5×28+4 → 83=2×28+27，尾波 4→27/28）。

**实测（同会话交替 A/B 3 轮×2 rep 中位，`cand_mbu` vs `cand_k1`）**
- kimi-k2-t1：531.655→**520.229 µs**（**−2.15%**，MBU **93.194→95.241%**）；样本 base
  `[530.04,530.48,531.32,531.99,532.28,532.57]`，cand `[518.77,519.52,519.66,520.80,520.98,522.96]`。
- 护栏：`ds-v3-t32-bf16` 64.581、`glm45-t32` 36.595、`ds-v3-t4096` 1040.796（配置不变/噪声内）。
- 精度：`cand_k1.py --level all` 全过 `[PRECISION_PASS]`。
- 顺带补测 glm45 `down_bk=384/512`（±`down_ns=2`）：36.65/36.95/37.03 vs 36.70，无收益否决。
- round7 快照汇总：全 6 例算术平均 MFU 36.758% / MBU **67.507%**；MBU 受限 4 例平均 **87.062%**；
  compute 2 例平均 MFU 93.131%。

**纠偏**：专家估算 kimi-t1 尾波 26 µs、可到 98%+ MBU；实测尾波仅 **14 µs**（4 尾块实测约 628 GB/s、
不是 420 GB/s），且 528.5MB/340.3µs=1.55 TB/s 已到本机可持续带宽，故 final 是 520 µs / 95.24% MBU，
不是 500–504 µs。专家方案的“主刀”方向正确，幅度高估。

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| tiny/decode 非 fused gemm_nt 的 `block_n` 要按「尾波核利用率」选：kimi-t1 `2S=36864`, bn=256→144=5×28+4（4 块尾波 ~14µs）→ bn=448→83=2×28+27，`gu_ns=2`；519–520 µs / MBU 95.2% | D | `examples/shared_expert_mlp_perf7/perf_opt/results/final_snapshot.json`、`results/summaries/k1_ab_*` | `cd examples/shared_expert_mlp_perf7 && source perf_opt/env.sh && $PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/SharedExpertMLPFwdOp.py --workload kimi-k2-t1 --tag x --repeats 2` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | `pattern-library`（kernel 波次对齐）+ 本 opt_log |
| 尾波带宽估算不能按「单核 105 GB/s × 4」线性推：kimi-t1 4 块尾波实测 ~628 GB/s（157 GB/s/核）；同类小 M 尾波/尾块收益应以实测为准，不能照纸面 1/28 算 | D | 同上 base/cand 差值 14.2µs / 14.68 MB | 同上 | — | 本 opt_log §R7.1 |
| glm45 decode down `down_bk=384/512` 无收益（36.65–37.03 vs 36.70），保持 `down_bk=128, ns=3` | D | `results/summaries/g45_*` | `--config '{"down_bk":512,"down_ns":2}'` | 同上 | 本 opt_log §R7.3 |

### Transferable Lessons（可迁移教训）

- **尾波 = tile 数对 28 的余数**：`tiles % 28 ∈ [1..7]` 时尾波核数不足 1/4，带宽吃不满；改 `block_n` 让余数落在 20–27 即可让尾波也读满 HBM（448: 83%28=27）。这是形状无关的通用规则。
- **不要跨会话比较小数收益**：kimi-t1 同会话交替 A/B 中位数差 −11.4 µs，跨会话单臂读数可能漂 ±2–3 µs。
- **专家给的物理估算要复算**：尾波真实成本 = 尾 tile 字节 /（尾块数 × 单核实际尾流带宽），4 核实测 157 GB/s/核（不是 105 也不是 420）；收益预测 500–504 µs 会超过设备可持续带宽 1.55 TB/s 的物理下限 511 µs，不可达。

## Stage 4 (perf) Round 8 Retrospective — decode gate/up 16 倍数掩码尾块 N-tile — 2026-12-28

任务目录：`examples/shared_expert_mlp_perf8/perf_opt/`。交付件 sha256 `430e39c6…`（round7 件 `278fbf48…`）。
采纳改动：`_decode_gu_bn(ffn)`（16 倍数 `[64..128]` 最小满足 `ceil(ffn/bn)≤28`）+ 新增
`_gemm_nt_gate_up_tail_program`（`an=min(bn,s-n0)` 裁剪 L1 权重、UB `n_pad=128` 静态切片 `dual_copy`、
SimdVF `update_mask(lanes,32)` 掩码尾 chunk、`if bx==nt-1` 静态写回分支）。`ds-v3-t32`（ffn=2048）→ `block_n=80`
（26 blocks，`gu_bk=512/gu_ns=2`，L1=393 KiB）；`glm45`（ffn=1536）仍 64 exact；tiny/prefill 不变。

**实测（交替 A/B 3 轮×2 rep 中位，`cand_k1` vs `cand_k2`）**
- `ds-v3-t32-bf16`：64.929→**63.480 µs**（**−2.23%**，MBU 85.668→**87.624%**，MFU 11.486→11.748%）。
- `ds-v3-t32-fp16`：64.770→**62.961 µs**（**−2.79%**，MBU 85.879→**88.346%**，MFU 11.514→11.845%）。
- 护栏：glm45 36.554、kimi-t1 521.228、t4096 1041.000（配置不变/噪声内）；精度 `--level all` `[PRECISION_PASS]`。
- 配置筛查（t32-bf16）：默认 `bn=80/bk=512/ns=2` 62.78 最佳；`bn=96`（专家方案，22 blocks）64.11 更慢；
  `bk=256` 63.20、`bk=256/ns3` 63.17、`bk=128/ns3` 63.80、`bn=112` 64.78。
- round8 快照汇总：全 6 例算术平均 MFU 36.874% / MBU **68.368%**；MBU 受限 4 例平均 **88.354%**。

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| decode 融合 gate/up 的 N tile 可由「只允许 VL=64 倍数、exact N」放宽为「16 倍数 + masked tail epilogue」：ffn=2048 时 128→16 块变 80→26 块，t32 bf16/fp16 −2.2%/−2.8%，MBU +1.9/+2.5pt | D | `examples/shared_expert_mlp_perf8/perf_opt/results/final_snapshot.json`、`results/summaries/k2_ab_*` | `cd examples/shared_expert_mlp_perf8 && source perf_opt/env.sh && $PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/SharedExpertMLPFwdOp.py --workload ds-v3-t32-bf16 --tag x --repeats 2` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library（masked tail epilogue 模板） |
| 均匀 N tile 的核数上限是 `ceil(ffn/16)` 约束：ffn=2048 时 16 倍数最大 26 块（bn=80），专家提的 bn=96 只有 22 块且实测更慢（64.11 vs 62.78）；28 块需非均匀宽度（24×80+4×32） | D | 同上 + `results/summaries/k2_bn96_bf16` | 同上（`--config '{"gu_bn":192}'`） | 同上 | 本 opt_log §R8.4 |
| 26 核×54 GB/s=1.41 TB/s 是当前 gate_up 实测上限：90% MBU 需 ≤61.8µs，当前 62.96–63.48，差 1.2–1.7µs；剩下空间在非均匀 28 块，不是 tile/block_k 调参 | D | `results/summaries/k2_bn80_bk256_*`、`k2_bn80_bk128_*`、`k2_bn112_bf16` | — | — | 本 opt_log §R8.4 |

### Transferable Lessons（可迁移教训）

- **masked tail epilogue 的模板**：非 64 倍数块宽 = `n_pad=ceil(bn/64)*64` 的 UB 缓冲 + L0C/UB 用静态切片 `dual_copy` + `update_mask(min(64,max(0,an-c*64)),32)` + 末尾 `if bx==nt-1` 静态写回分支；这套模式可复用到任何融合 epilogue 的 N 尾块/非 VL 倍数块。
- **核数不是越多越好，是「块数 × 单核流率」撞 HBM 屋顶前选最大块数**：26 核×~54GB/s=1.41TB/s，与实测完全一致；切到 32 块会跨两波（历史 −24%），切到 22 块（bn=96）流数不够（−2.2%）。
- **专家方案要按 16 对齐和波次规则实算**：均匀 `bn=96` 看起来「22 核接近 28」但比 `bn=80/26 核` 慢；选参规则必须按 `ceil(n/bn)≤28` 的最大块数（最小合法 bn），不是照专家的 32 倍数直觉。

## Stage 4 (perf) Round 9 Retrospective — 90% MBU 冲刺摸底（无采纳）— 2026-12-28

任务目录：`examples/shared_expert_mlp_perf9/perf_opt/`；交付件保持 round 8 `430e39c6…`（无变化）。

### 1. mode=0 全局跨核屏障 — ✅ AIV-only 可用
- `T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 14)` / `wait_flag(0, "PIPE_S", 14)` 编译通过；源码：
  `asc_sync_inter_arrive(PIPE_MTE3, 14); asc_sync_inter_wait(PIPE_S, 14);`
- CANN `dav_3510/kernel_operator_sync_impl.h` 的 `SyncAllImpl`：AIV-only 全局屏障 = `ffts_cross_core_sync(mode=0, flag=14)`
  + `wait_flag_dev(14)`；MIX(AIC+AIV) = 两级（AIC/AIV 间 intra flag 12/13 + AIC 间 mode0 flag 11）。
- 最小运行测试（4 blocks 写→屏障→读邻块 ×20 轮）→ **`MODE0_BARRIER_PASS`**。
- 结论：**mode=0 是真实的全局屏障**（此前把「T.sync_grid 无 lowering / 手工 flag 未认证」当作不可用是过保守）；
  但 MIX mega-kernel 仍需两级屏障与两阶段混合调度，本轮未实现。

### 2. 双宽度 28 块 gate_up（cand_k3）— ❌ 变慢
- 实现 preview：`_decode_gu_2w` + `_gemm_nt_gate_up_2w_program`（动态宽度 + 掩码尾块 + 静态宽度写回分支），
  精度 `--level all` `[PRECISION_PASS]`；t32 16×80+12×64、glm45 12×64+16×48。
- 实测：t32-bf16 63.480→**68.035**（gate_up 46.04）、t32-fp16 62.961→**66.210**、glm45 36.374→**38.159**。
- 原因：**makespan = 最长块时间**；`16×80` 仍留 width-80 关键路径（单块字节与 26×80 相同），
  width-64 块提前空闲；再叠加动态宽度 `if_then_else`/动态 extent copy 开销。16 倍数约束下 26×80 / 24×64 已最优。

### 3. 配置筛查与权重提示 — ❌ 全部无收益/噪声
- kimi-t1：`down_ns=2` 520.39 / `down_bk=256,ns2` 520.72 / `down_bn=128` 组合 522–525（base 520.47）。
- ds-v3-t32-bf16：base 63.85；`down_bk/ns` 组合 63.5–67.3、`gu_bk=448` 64.54 → 无稳定收益。
- glm45：`down_ns=2` 36.73 vs 36.37（变差）。
- `cand_wload2`（仅 mt==1 权重 `NOTALLOC_KEEP`，含 tail/exact/down）交替 A/B 3×2 rep：glm45 −0.36%（36.304→36.175）、
  t32-bf16 −0.08%、t32-fp16 −0.48%（62.814→62.511），样本重叠 → 噪声内，不采纳；与 round6 一致。

### 4. M=1 融合 silu_mul — 仅分析
- 方案：内部 act pad 16 行 + down m=16 + 返回 `out[:1]`，可复用融合 gate/up（需 M-tail 变体），
  省 ~3.7µs → kimi-t1 ~516.5µs（MBU ~95.9%），4 例均值 +0.2pt；未实现。

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 昇腾950 的全局跨核屏障不是 `T.sync_grid`，而是 `T.ascend_cross_core_set_flag(0, pipe, flag)`/wait → `asc_sync_inter_arrive/wait`（AIV-only 同 CANN SyncAll flag14；MIX 需 intra 12/13 + inter AIC 11 两级）——已实测可编译且 4×20 轮正确 | D | `examples/shared_expert_mlp_perf9/perf_opt/experiments/{mode0_compile_test.py,mode0_run_test.py}`、`results/final_snapshot.json` | `cd examples/shared_expert_mlp_perf9 && source perf_opt/env.sh && $PY perf_opt/experiments/mode0_run_test.py` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library 同步章节（更正「跨核 flag 不可用」） |
| 「加核提速」要按 makespan 而不是平均核数算：双宽度 28 块 `16×80+12×64` 因 width-80 关键路径不变而慢 4–7%（68.0/66.2/38.2 vs 63.5/63.0/36.4）；glm45/t32 的 gate_up 已达短 kernel 实测 1.41TB/s 上限 | D | `results/summaries/k3_smoke_*`、`results/final_snapshot.json` | `--impl cand_k3.py` | 同上 | 本 opt_log §R9.2 + pattern-library 尾波/makespan 段 |
| 短 kernel（20–40µs）的可持续带宽只有 ~1.41TB/s（约 28×50GB/s + ramp），不是长 kernel 的 1.55TB/s；1× `down_bn=128` 等小 tile 还会把 down 拉慢 2–5% | D | `results/summaries/k3_t1_*`、`k3_t32_*` | `--config` 如表 | 同上 | 本 opt_log §R9.3 |

### Transferable Lessons（可迁移教训）

- **先查原生指令再下"不可用"结论**：`T.sync_grid()` 无 lowering 不等于没有全局屏障；`asc_sync_inter_*`（mode 0）在 CANN dav_3510 上就是 `SyncAll` 的底层原语，且普通 TileLang 可编译运行。
- **并行加速看最长块（makespan）**：把 26×80 拆成 28 块（16×80+12×64）不降低任何现有块的宽度，关键路径不变；加核只有把 **最大单块工作量** 降下来才有效（否则需非 16 倍数宽度或 split-K）。
- **短 kernel 的带宽天花板低于长 kernel**：t32 gate_up 42µs 达 1.41TB/s（28×50GB/s + ~3µs ramp），而 kimi-t1 长 kernel 可达 1.55TB/s；用长 kernel 的 1.55 估短 kernel 会高估 10%。
- **反复被否决的候选要留档**：权重 `NOTALLOC_KEEP`（mt==1）在 round6 与 round9 两次交替 A/B 都是噪声/不一致，不应再审。

## Stage 4 (perf) Round 10 Retrospective — MIX Mega-Kernel 与 M=1 融合实测（无采纳）— 2026-12-28

任务目录：`examples/shared_expert_mlp_perf10/perf_opt/`；交付件保持 round 8 `430e39c6…`。

### 1. 工具链：patched TileLang 可用但非 stock
- `/workspace/lvpanhao/advanced_compiler_agent/tilelang-built-install` 带 `ScopedMixExtractCube/Stitch`（上游 v0.1.15 +
  `scoped_mix.cc`）；`moe_opt/scoped_mix_verify.py` probe_a/probe_b 编译运行通过（含 mode0 AIC/AIV 全核屏障、
  mode2 AIC↔AIV flags）。**stock `venv-ascend950` tilelang 0.1.15 没有 ScopedMix pass** → 依赖它的候选无法直接交付。

### 2. glm45-t32 MIX Mega-Kernel（cand_mega）— 正确但仅 −2.09%
- 实现：`T.Kernel(28)` + `T.Cube()`（Phase1 bid<24 gate/up 双 L0C → RAW fixpipe；mode2 等 AIV；Phase2 bid<27
  down → OUT）+ `T.Vector()`（RAW→门控→ACT；`set/wait(0,"PIPE_MTE3",14)` AIV 全核屏障；`set(2,"PIPE_MTE3",1)` 通知 AIC）。
- 校验：`--level all` `[PRECISION_PASS]`（105 s）；20 轮随机压力通过（rel ≤1e-2，bf16 ulp 级）。
- 交替 A/B（2 轮×2 rep，4 样本中位）：base 36.807 µs → **36.040 µs**（**−2.09%**，MBU 同会话 81.236→82.966%）。
- 为何不是 3 µs：T_op=求和 kernel Task Duration，**不含 launch gap**；mega 只省第二 kernel prologue（<1 µs），
  两阶段仍各自 cold-start 流水，且 RAW 写/读（~393KB）+ 门控 Vector 串行 + 屏障把收益抵消到 ~0.8 µs。

### 3. ds-v3-t32 Mega — ❌ 全部更慢
- L1 组合超限：阶段1 393,216 B + 阶段2 ns3 221,184 B = 614,400 > 524,288，被迫压 stage 或改 bk：
  默认（ns2=1）bf16 **67.979** / fp16 **69.523**；`gu_ns=1`（ns1=1,ns2=3）**64.267**；
  `gu_bk=256`（ns1=2,ns2=3）**63.718** — 均慢于 round8 63.480/62.961。

### 4. kimi-t1 M=1 融合（cand_m1）— ❌ +19.1% 变慢
- 方案：内部 act pad 16 行、fused gate/up（bn=224,bk=256,ns=2，nt=83 persistent）+ down m=16 + 返回 `out[:1]`；
  stock tilelang 可编译运行，但 T_op **619.805 µs**（gate_up_m1 444.104 + down 175.701）vs round8 **520.229 µs**。
- 原因：83 个 tile × 每 tile 融合 epilogue（dual_copy L0C→UB + SimdVF + dual_copy 写回）≈1.2 µs/tile ≈100 µs，
  远超省掉的 `silu_mul` 3.7 µs；大 N 场景独立 silu_mul kernel 反而更优。

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 单 launch mega-kernel **不必然降低本算子 T_op**：T_op 是 kernel Task Duration 之和，不含 launch gap；只有阶段2 流水启动/权重预取能与阶段1 重叠才有收益，而 gate_up 阶段已打满 HBM（1.3–1.4 TB/s）——glm45 mega 仅 −2.09%（36.807→36.040 µs），t32 因 L1 组合超限降 stage 反而 +1.4~8% | D | `examples/shared_expert_mlp_perf10/perf_opt/results/final_snapshot.json`、`results/summaries/mega_*` | `cd examples/shared_expert_mlp_perf10 && source perf_opt/env.sh && $PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/cand_mega.py --workload glm45-t32 --tag x --repeats 2` | tilelang 0.1.15 + ScopedMix built-install（非 stock） | pattern-library（融合/L2/launch 认知）+ 本 opt_log |
| ScopedMix 补丁构建（`/workspace/lvpanhao/advanced_compiler_agent/tilelang-built-install`）提供 T.Cube/T.Vector + mode0/mode2 同步（probe A/B 通过），但 stock venv-ascend950 无此 pass；交付候选若依赖它需先把补丁合入正式工具链 | D | `moe_opt/scoped_mix_verify.py`（probe a/b 通过）、`examples/shared_expert_mlp_perf10/perf_opt/cand_mega.py` | `cd moe_opt && PYTHONPATH=/workspace/lvpanhao/advanced_compiler_agent/tilelang-built-install $PY scoped_mix_verify.py --probe b --iters 4` | tilelang 0.1.15 + ScopedMix patch / CANN 9.2.1 | 编译器能力申请（CG-2026-0018 续） |
| 把 silu 门控融进 GEMM epilogue 只在 **tile 数少** 时划算：kimi-t1 M=1 融合 bn=224 → 83 tile × ~1.2µs/tile epilogue ≈100µs，T_op 520.2→619.8µs（+19.1%）；unfused + 独立 silu_mul（3.7µs/18432 列）更优 | D | `results/summaries/m1_smoke`、`cand_m1.py` | `--impl cand_m1.py --workload kimi-k2-t1` | 同上（stock 可运行） | 本 opt_log §R10.4 |

### Transferable Lessons（可迁移教训）

- **区分 wall 时间与 T_op（kernel duration 求和）**：砍 launch 次数能降 host launch gap，但只有在 Task Duration 的 per-kernel prologue 占比较大时才降 T_op；短 kernel 的第二阶段 cold-start 流水线不会因为合并进同一 kernel 而消失。
- **Mega-kernel 的收益前提是跨阶段重叠**：要么阶段2 的权重预取能在阶段1 HBM 未饱和时做，要么阶段1 的尾波/空闲核能为阶段2 预取；否则只是把两个串行阶段放进同一 kernel，还多出屏障与中间 GM 往返。
- **L1 预算要按全 kernel 同时存活算**：两阶段缓存分开分配（本次编译器未复用），t32 mega 阶段1 393KB + 阶段2 221KB 超过 512KB，被迫把 down 降到 ns=1（-8%）或改 bk，直接判负。
- **融合 epilogue 有每 tile 固定成本（~1.2 µs）**：N 很大（83 tile）时会把省下的独立激活 kernel（3.7 µs）放大成 +100 µs；先算 `tiles × epilogue_cost vs activation_kernel_time` 再决定。

## Stage 4 (perf) Round 11 Retrospective — PMU + 消融 + silu_mul 单波修复（采纳）— 2026-12-28

任务目录：`examples/shared_expert_mlp_perf11/perf_opt/`；交付件 sha256 `11d5443d…`（round10 件 `430e39c6…` 备份
`kernel/history_version/SharedExpertMLPFwdOp_pre_silu_bn.py`）。

### 1. PMU（raw PipeUtilization mean/max）
- t32-bf16 gate_up(26 blk)：mte2 **0.962/.974**、mte2_active_bw 66.4 GB/s、cube 0.138、mte1 0.238、scalar 0.027、
  aiv_vec 0.003、aiv_mte3 0.007；down：mte2 0.944/.955、fixpipe 0.014、scalar 0.036。
- glm45 gate_up(24 blk)：mte2 **0.934–0.940**、mte2_active_bw 74–75 GB/s、cube 0.143、aiv_vec 0.004；
  down：mte2 0.909–0.919、scalar 0.057–0.08、fixpipe 0.024。
- 结论：全部 kernel 为 AIC MTE2 瓶颈，实测 MTE2-active 有效带宽 ≈ **1.45 TB/s**；aiv_vec 仅 0.3–0.4%。

### 2. 三档剥离消融（gate_up，同会话 2 rep）
| 档 | t32-bf16 | glm45 |
|---|---:|---:|
| ① 纯拷贝无 gemm | 50.164（无效：无 MTE1 consumer 同步退化） | 33.296（无效） |
| ② GEMM + fixpipe RAW（去 epilogue） | 42.084 | 23.111 |
| ③ 生产 full | 41.960 | 23.718 |

- t32：full vs gemm_fix 差 −0.12 µs → **epilogue 暴露≈0**（被流水完全掩盖）；
- glm45：full vs gemm_fix +0.61 µs → **epilogue 暴露≈0.61 µs（2.6%）**；
- 剩余差距 = MTE2 96%/94% 忙 × 1.45 TB/s + ~1.2–1.6 µs fill/drain；纯 DMA 档不能当 HBM 屋顶（缺 consumer 调度）。

### 3. kimi-t1 stock 小测
- **采纳** `_build_silu_mul` 单波 bn 规则（最小 VL 倍数使 `mt*ceil(N/bn)≤VECTOR_CORES` 且 UB 允许）：
  kimi-t1 bn 256→**384**（72→**48 blocks** 单波）；silu kernel 3.72→**2.91 µs**（−22%，−0.81 µs）；
  交替 A/B（3 轮×2 rep 中位）518.883→**517.618 µs**（−0.24%），MBU 95.488→**95.721%**；
  精度 `--level all` `[PRECISION_PASS]`（29.1 s）。
- 否决：`down_bk=384, down_ns=2`（520.826 vs 519.909，down 177.12 vs 176.05）。
- round11 快照：全 6 例算术平均 MFU 36.874% / MBU **68.448%**；MBU 受限 4 例平均 **88.474%**。

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 短 kernel（20–40µs）的 gate_up/down 均为 AIC MTE2 瓶颈（mte2 0.91–0.97，aiv_vec 0.3–0.4%），实测有效带宽 ≈1.45 TB/s + 1.2–1.6µs fill/drain；epilogue 在 t32 零暴露、glm45 仅 0.61µs——继续优化须靠跨 kernel 重叠而非 epilogue/tile | D | `examples/shared_expert_mlp_perf11/perf_opt/results/final_snapshot.json`、`results/summaries/r11_abl_*` | `cd examples/shared_expert_mlp_perf11 && source perf_opt/env.sh && $PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/../ablate_gu.py ...` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library perf 段 |
| `_build_silu_mul` 的 block 数要落在 ≤56 AIV 单波内：固定 bn=256 使 N=18432 切 72 块跑 2 波（56+16）；改用最小 VL 倍使 `mt*ceil(N/bn)≤56`（kimi-t1 bn=384→48 块）→ silu 3.72→2.91µs，T_op −0.24% | D | `results/summaries/r11_silu_ab_*`、`perf_records.jsonl`（r11-silu-bn-merged） | `capture.py --impl .../cand_silu.py --workload kimi-k2-t1` | 同上 | pattern-library（Vector kernel 波次对齐） |
| 纯 DMA 消融若无 MTE1 consumer 会比 full 还慢（t32 50.2 vs 42.0、glm45 33.3 vs 23.7）：不能直接拿掉 gemm 来测 HBM 屋顶；用“gemm+fixpipe 去 epilogue”作为有效无-epilogue对照 | D | `results/summaries/r11_abl_dma_*`、`r11_abl_gemmfix_*` | 同上 | 同上 | 本 opt_log §R11.2 |

### Transferable Lessons（可迁移教训）

- **先看 PMU 再猜上限**：aiv_vec 0.3–0.4% 直接排除“epilogue 暴露 3.9µs”的假设；MTE2 ratio 0.96 + 1.45TB/s 才是可解释的账。
- **消融要选有效对照**：去掉 gemm 的“纯拷贝”会破坏 MTE2/MTE1 流水同步反而变慢；用 gemm+fixpipe 当无-epilogue 基线才公平。
- **Vector 小 kernel 也要对齐 56 核一波**：72 blocks 在 56 核上多跑 16 块尾波；改为 48 blocks 单波直接省 0.8µs（−22%）。
- **ScopedMix 补丁不作为 stock 交付依赖**：路线 1 需先合入正式工具链；当前 stock 下可做的实质收益只有这类小 kernel 布局修复。

## Stage 4 (perf) Round 12 Retrospective — Stock 自动 Mix 探针 + Memory PMU + 配置小测（无采纳）— 2026-12-28

任务目录：`examples/shared_expert_mlp_perf12/perf_opt/`；交付件保持 round 11 `11d5443d…`。

### 1. Stock 自动 Mix 单 Launch 探针（无 ScopedMix）
- 可编译：同一 prim_func 内 Phase1（gate_up + `T.dual_copy` 写 ACT）+ Phase2（down gemm）编成 `__mix__(1,2)`；
  编译器自动插本地 intra 同步：AIC `intra_arrive(FIX,1/17)` → `intra_wait(MTE2,16/0)` → Phase2 ACT 读；
  AIV `intra_wait(V,1)` → SimdVF → `ub2gm(ACT)` → `intra_arrive(MTE3,0)`。
- 但跨块全局屏障无法在 stock assign_core 下安全表达（生成码证据）：
  1) AIC-only mode0 `set/wait(0,"PIPE_FIX",15)` 编译落在 AIC，但排在 `intra_wait(16/0)` 之前（行48-49 vs 50-51）
     → AIC 在本地 AIV 写完 ACT 前过全局屏障，Phase2 跨块读 ACT 竞态；
  2) AIV→AIC 手工 `set(2,"PIPE_MTE3",15)+wait(2,"PIPE_M",15)` → Fatal（flag 同时落 Vector/Cube）；
  3) `wait(2,"PIPE_MTE2",15)` 能编但 wait/arrive 都落 AIV（line80 wait 早于 line88 arrive）→ 无效；
  4) 屏障用 `PIPE_MTE2` → Fatal ambiguous；dummy ACT copy 依赖被调度到 Phase2 循环之后，屏障顺序不变。
- 结论：stock 自动 Mix 能编单 launch，但无合法全局屏障落点；未功能运行/未测性能；路线 1 仍需编译器支持。

### 2. Memory PMU 逐字节对账
| kernel | read_main (MB) | 权重 (MB) | 重复读 (MB) | 重复读占比 |
|---|---:|---:|---:|---:|
| glm45 gate_up (24 blk) | 39.32 | 31.46 | A×24=7.86 | 20.0% |
| glm45 down (27 blk) | 18.38 | 15.73 | ACT×27=2.65 | 14.4% |
| t32-bf16 gate_up (26 blk) | 70.65 | 58.72 | A×26=11.93 | 16.9% |
| t32-bf16 down (28 blk) | 33.03 | 29.36 | ACT×28=3.67 | 11.1% |
| kimi-t1 gate_up (28 blk) | 529.6 | 528.5 | A×28≈0.4 | ~0.1% |

- 每块重读 A/ACT 使 decode 实际 MTE2 读流量比声明字节多 11–20%；加上两 kernel 各 1.2–1.6µs fill/drain，
  即声明 MBU 的剩余上限；`read_main` 与 `GM_to_L1` 完全一致（MTE2 搬运口径，不区分 L2 命中/HBM 实读）。

### 3. 配置小测（否决）
- glm45 `gu_bk=320, gu_ns=3`：37.398 vs 37.312 → 无收益；
- glm45 `down_ns=4`：交替 A/B 3×2 rep，base 36.181 → cand 36.667（+1.34% 更慢）；
- t32-bf16 `down_ns=4`：64.112 vs 64.225（session）/63.480（round8）→ 否决。

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| Stock tilelang 自动 Mix 可把两阶段 gemm+dual_copy 编成单 `__mix__`，但跨块 AIV→AIC 全局屏障在 assign_core 无合法落点（AIC 屏障排在 auto intra_wait 之前；手工 flag 冲突/误落 AIV）——单 launch 路线必须先补编译器调度能力 | D | `examples/shared_expert_mlp_perf12/perf_opt/experiments/stock_automix_probe2.asc`、`opt_log.md` | `cd examples/shared_expert_mlp_perf12 && source perf_opt/env.sh && $PY perf_opt/experiments/stock_automix_test2.py` | tilelang 0.1.15（stock，无 ScopedMix）/ CANN 9.2.1 | 编译器能力申请（CG-2026-0018 续） |
| Memory PMU：decode gate_up/down 的 MTE2 读流量 = 权重 + 每块重读 A/ACT，使实际流量比声明字节多 11–20%（glm45 A 20%/ACT 14.4%；t32 A 16.9%/ACT 11.1%；kimi-t1 A 0.1%）——这是声明-MBU 上限的直接来源 | D | `results/final_snapshot.json`（memory_pmu）、`experiments/` 归档 | 读取 raw `Memory_*.csv` | 同上 | pattern-library perf 段 / 本 opt_log §R12.2 |
| 参数再调无收益：glm45 `gu_bk=320,gu_ns=3` 无变化；`down_ns=4` 在 glm45 交替 A/B 反而 +1.34% 慢（单轮 −0.63µs 是噪声）；t32 同配置也慢 | D | `results/summaries/r12_*` | `--config ...` | 同上 | 本 opt_log §R12.3（避免重试） |

### Transferable Lessons（可迁移教训）

- **能编≠能跑对**：stock 自动 Mix 把两阶段合进单 kernel 后，跨块全局屏障的**调度位置**比语法更重要；AIC-only barrier 落在 auto intra_wait 之前就是竞态，必须看生成码验证同步点。
- **跨核 flag 的 assign_core 规则**：同 flag 的 set/wait 在同一 control scope 必须同核类型（Pipe 决定：MTE3/V→Vector，M/MTE1/FIX→Cube，S/MTE2 模糊报错）；想 AIV set→AIC wait 必须换编译器（ScopedMix 显式作用域）或拆作用域。
- **Memory PMU 对账法**：`read_main_MB = 权重 + blocks × A_bytes` 的精确相等能直接量化“无收益但对 MTE2 有害”的重复读占比，判断 MBU 天花板。
- **小收益必须交替 A/B**：`down_ns=4` 单轮显示 −0.63µs，3 轮×2 rep 交织后实为 +1.34% 慢——两次都验证会话漂移会伪装收益。

## Stage 4 (perf) Round 13 Retrospective — 配置筛查 + Stock 小改（全部否决）— 2026-12-28

任务目录：`examples/shared_expert_mlp_perf13/perf_opt/`；交付件保持 round 11 `11d5443d…`。

### 1. Stock 自动 Mix 探针（作用域拆分）
- `set(2,"PIPE_MTE3",15)` 放 `if bid>=0`、`wait(2,"PIPE_M",15)` 放 Phase2 `if bid<27` 仍 Fatal：
  `flag 15 resolves to both Vector and Cube cores`；assign_core 的作用域不隔离同 flag 的核推断，Round 12 结论不变。

### 2. L2Cache PMU
| kernel | aic_read_hit_rate 均值 | raw_hit_ratio |
|---|---:|---:|
| glm45 gate_up / down | 18.8% / 13.8% | 31.8% / 20.6% |
| t32-bf16 gate_up / down | 15.8% / 10.7% | 27.6% / 16.8% |
| kimi-t1 gate_up | 0.2% | 0.4% |
- A/ACT 并非 100% L2 命中（读命中 11–19%），每块重读会产生真实 miss，与 +11–20% MTE2 实读流量一致。

### 3. 配置筛查（2 rep，全部无收益/噪声/更慢）
- glm45：base 36.912；`down_bk=192/ns3` 37.072、`ns4` 37.140、`down_bk=256/ns4` 36.931。
- t32-bf16：base 63.010；`gu_bk=256/ns4` 62.910、`down_bk=256/ns3` 63.743、`down_bk=128/ns4` 62.708、`ns5` 62.869、`ns6` 62.988。
- kimi-t1：base 519.513；`down_bk=256/ns3` 521.114、`down_bk=128/ns4` 518.617、`ns5` 520.549、`ns6` 518.888、`gu_bk=256/ns2` 520.031。

### 4. 候选小改（含 3×2 rep 交替 A/B）
| 候选 | 结果 | 判定 |
|---|---|---|
| cand_silupipe（tpb==1 去双缓冲） | kimi-t1 silu 3.075 vs 2.870；T 519.754 vs 518.748 | 更慢 |
| cand_static（gemm_nt+tail 静态宽度分支） | t32-bf16 63.511 vs 63.060；gate_up_tail 42.666 vs 41.722（+0.94µs） | 流水内分支有害 |
| cand_static_down（仅 gemm_nt 静态宽度） | glm45 A/B 36.467→36.349（−0.32% 噪声；down 12.758→12.742） | 噪声内 |
| cand_unroll（epilogue 16 行展开） | glm45 A/B 36.467→36.673（+0.57%） | 更慢 |
| cand_nohint（decode 关 WBH_FV） | glm45 A/B 36.467→36.236（但 down 变慢 12.758→12.824）；t32 63.499 vs 63.060 | 噪声/更慢 |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| decode 的 A/ACT 重读不是 100% L2 命中：L2Cache 读命中率仅 10.7–18.8%（kimi-t1 0.2%），结合 Memory PMU 的 +11–20% MTE2 实读流量，可解释声明-MBU 上限 | D | `results/final_snapshot.json`（l2cache_pmu）、`experiments/` 副本 | 读 raw `L2Cache_*.csv` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | pattern-library perf 段 |
| 在 `T.Pipelined` 循环内加 `if pid==nt-1:` 静态 copy 分支会破坏调度：t32 gate_up_tail 42.67 vs 41.72µs（+2.3%）；静态宽度若要做必须在循环外分核/分程序，不能放循环内 | D | `results/summaries/r13c_static_t32`、`cand_static.py` | `capture.py --impl cand_static.py --workload ds-v3-t32-bf16` | 同上 | 本 opt_log §R13.4 |
| 多个「看起来合理」的 stock 小改实测都在噪声内/更慢：silupipe（silu +0.2µs）、unroll（+0.57%）、static_down（−0.32% 噪声）、nohint（−0.63% 但 down 变慢）——已无参数/小改空间，需改算法/工具链 | D | `results/final_snapshot.json`（candidate_screen）、`r13ab_*` | 3×2 rep 交替 A/B | 同上 | pattern-library（避免重试） |

### Transferable Lessons（可迁移教训）

- **分支不能进 `T.Pipelined` 体内**：即使只在最后一块走不同静态宽度，放进循环内也会打断 MTE2 流水（t32 gate_up_tail +0.94µs）。
- **L2Cache 指标要与 Memory 指标配合看**：`read_main` 是 MTE2 搬运总量；L2Cache 命中率（10–19%）才能说明其中有多少真实 miss。
- **小改的“单轮改善”几乎都是时钟漂移**：本轮 silupipe 单轮与 A/B 方向相反（screen 似乎有收益、A/B 反而更慢）；只有 3×2 rep 交织 A/B 可信。
- **单 launch mega 的阻塞点在编译器调度而非语法**：作用域拆分也无法让同 flag 的 AIV set / AIC wait 分核；需要正式编译器支持。
