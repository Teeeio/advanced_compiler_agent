# RETROSPECTIVE — rope (op level)

Stage 5 integration retrospective for `RoPEFwdOp` (migration-harness). Per-function
retrospectives for `_rope_positions_kernel` live in
`examples/rope/_rope_positions_kernel/RETROSPECTIVE.md`.

## Stage 5 (integrate) Retrospective — harness integration — 2026-11-23

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Integrate-flow | `integrate_kernel.py` 用 wrapper 的 `parse_wrapper_imports` 结果直接生成聚合 `__init__.py`，对「找不到定义」的名字只写一行 `# [warn] ... not found in integrated modules` 却仍放进 `__all__`；Stage 3 迁移把 GPU 的 `_head_units` 折进 factory 时，wrapper 仍 import 两个名字 ⇒ 首次集成直接 `[error] import smoke test FAILED`，且 `from <pkg> import <name>` 报错行指向 `__init__.py`（易误判为聚合文件写错） | `tileops/kernels/rope/rope/integration_log.md`#调试历史 attempt 1'；集成输出 `[error] import smoke test FAILED` + 旧 `rope_kernel/__init__.py` 的 `__all__` 含 `_head_units` | `gen_init_py`：未定位到定义的名字**不写进 `__all__`**（只留 warn 注释），并在 smoke 失败时把该 warn 提升为失败原因输出 | R |
| Integrate-flow | `rewrite_wrapper_import` 的 perf_opt 注释块取自**改造前** wrapper 的 import 名单：基线收敛成单名 import 后，注释块仍留着 `# from .rope_kernel.perf_opt._head_units import _head_units`，指向一个永远不会存在的 perf_opt 模块（Stage 4 会照它建文件） | `tileops/kernels/rope/rope/integration_log.md`#调试历史 attempt 3；修复前后 `rope.py` 选源块对比 | perf_opt 行只在 `defining_module` 命中的名字上生成（与基线名单同源），不要复用改写前的 AST 名单 | R |
| Constraint-doc | 平台 workflow 的 Stage 5 段只给 `TILEOPS_TASK_DIR=... python -m tileops.reporting.cli run --op ... --prof-mode msprof`，未写解释器、cwd 与 `TILEOPS_TASK_DIR` 的绑定关系；本机 `execution.precision_command` 模板的解释器无 torch（Stage 3 已记），Stage 5 只能沿用调度口径的 venv 解释器 | `.agents/platforms/toolchains/ascend/workflow.md` L49；`statectl platform` 的 `execution.precision_command[0]` | workflow.md Stage 5 段补一行：解释器取任务 venv（`/workspace/venv-ascend950/bin/python`），cwd 为 `examples/TileOPs`，并同时导出 `TILEOPS_TASK_DIR` | R |
| Integrate-flow | 集成脚本 `sync_wrapper_ascend_mode` 把 `ascend_mode` 写在 `meta.kernel_class_name` 指定的类（本任务 `RoPENeoxPositionIdsKernel`）上，而 Stage 5 门禁只在**直接继承 `Kernel`** 的 class body 内查找该赋值（本 wrapper 直接继承 `Kernel` 的是 `_RoPEPositionsKernel`）⇒ 两者对同一个 wrapper 必然冲突，门禁报 `S5-ASCEND-MODE`（`class_modes` 为空）；同理 `gen_init_py`/报告引用目录（`integration_report.json` 该在 `{op_slug}_kernel/` 还是 `{op_slug}/`）脚本与门禁也不一致 | `examples/TileOPs/tileops/kernels/rope/rope/rope_kernel/integration_log.md`#门禁修正；`rope.py` 的 `ascend_mode` 位置（修复前后）vs `.agents/tools/toolchains/tileops_contract.py` L160-184 | `sync_wrapper_ascend_mode` 应写「直接继承 `Kernel` 的类」（或自底向上找第一个带 `Kernel` base 的类），并把 `integration_report.json` 直接写进 `{op_slug}_kernel/`，与门禁口径统一 | R |
| Integrate-flow | 门禁的 `S5-REPORT-STALE` 比较 `run.json` 与 wrapper/`__init__.py`/kernel 的 mtime，因此**任何** wrapper 胶水改动（含纯注释）都会让已通过的 report 失效并强制整轮重跑（约 2.5 min + 7 次 msprof 采集）；调度口径却写「不要重跑，除非修正触及 kernel」——两者矛盾 | `.agents/tools/toolchains/tileops_contract.py` L345-354；本任务 attempt 3/4 各触发一次整轮重跑 | 在 stage-5 文档里写明「wrapper 任何改动都会使 report 过期」，或让 staleness 只比较 kernel 文件（胶水改动不改变 device 结果） | R |
| Integrate-flow | 集成后包内出现两份互相矛盾的来源说明：模块 docstring 与 `# Part A: ... extracted by extract_tl_kernel.py` 注释仍说 import 的是 GPU 提取件，紧随其后的选源块却指向 `rope_kernel`（Stage 3 产物）；下游必须自行判断哪份是真 | `tileops/kernels/rope/rope/rope.py` L64-73（注释）vs 其后的 Kernel source selection 块 | 改写 import 时把描述旧 import 的相邻注释一并替换或标注 `[superseded by Stage 5]` | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| 950PR 上 SIMT 逐元素 kernel 的向量化 GM 访问要求基址**至少 8 B 对齐**：fp16 元素偏移 1(2 B)/2(4 B)/3(6 B)/10(20 B) 全部触发 ACL `device error type 3, error code 507035`，偏移 4(8 B)/8(16 B)/12(24 B)/16/32/128 全部正确且 `max_diff=0`；同样的未对齐视图跑纯 `torch` 算子正常 ⇒ 限制来自 kernel 的向量化访问，不是后端/驱动不支持该视图 | `examples/TileOPs/tileops/kernels/rope/rope/rope_kernel/integration_log.md`#调试历史 attempt 1（偏移网格）；`tileops/kernels/rope/rope/rope.py::_RoPEPositionsKernel._aligned`（docstring 记录实测结论） | `pytest tests/ops/test_rope.py -k off_a_vector_boundary`（wrapper 未做对齐归一化时必失败）；偏移网格探针当时为 `/tmp/opencode/rope_s5_probe/probe_offsets.py <元素偏移>`（非持久路径，逻辑见 integration_log） | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 1 卡 | `.agents/platforms/toolchains/ascend/references/programming.md`（GM 对齐条款）+ `knowledge/PL-950-row-primitives.md` |
| RoPEFwdOp 在 950PR 上的 msprof 端到端基线（7 条 manifest workload，`units_per_block=2048`，SIMT 主选路径）：prefill 4k bf16 430.4 us / fp16 429.8 us、b2-2k fp32 671.1 us、gptj-prefill fp16 330.0 us、phi-2 query-only bf16 141.3 us、decode b64 bf16 10.93 us、gptj-decode b32 fp16 10.30 us；roofline 利用率 2.93 %-8.39 %，decode 两例落在 launch 地板（~10 us）。注意 fp32 b2-2k 的 ratio 跨轮抖动（10.82 % → 6.25 %，同 670 us 级 latency）：roofline 的字节数按「随机 positions 命中的不同行数」计，latency 才是稳定量 | `examples/TileOPs/reports/tileops/20261123_101035_110884_RoPEFwdOp/run.json`（`summary` + `performance.cases`）；前一轮 `20261123_100523_011640_RoPEFwdOp/run.json` 对比 | `cd examples/TileOPs && TILEOPS_TASK_DIR=<task> python -m tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof`（`invalid_profile_count=0`） | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 1 卡 | `bottlenecks.md`（950 真机常数）+ Stage 4 perf 基线 |
| 「未对齐即归一化」的 wrapper 胶水模式：`data_ptr() % _VECTOR_ACCESS_BYTES != 0 → clone()`（positions/query/key/offsets 统一），值/形状/dtype 不变、对齐输入零开销，kernel 与 DESIGN.md 保持与 Stage 3 产物逐字节一致；比在 kernel 里加对齐分支更小、更可回归 | `tileops/kernels/rope/rope/rope.py::_RoPEPositionsKernel._aligned` + `forward`（4 处调用点）；`rope_kernel/history_version/rope_s5_attempt2_pre_fix.py` 对照 | `pytest tests/ops/test_rope.py -k off_a_vector_boundary`（修复前 2 failed / 修复后 2 passed，同一 wrapper 无 kernel 改动） | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | `.agents/skills/add-npu-op/references/`（集成胶水清单）+ pattern-library（memory-contract glue） |
| 设备错误 `507035` 的归因方法：该错误在**下一个 acl 调用**处才抛出（本例先是参考实现的 host→device 拷贝，再是同进程后续用例的 `_tables` 拷贝），按 traceback 位置会误判为「用例/参考实现问题」；正确做法是「对齐/未对齐 × kernel/纯 torch」四格探针 + 每格独立进程（一次设备错误会污染整个进程 NPU 上下文，后续失败都是连带噪声） | `integration_log.md`#调试历史 attempt 1（四格探针 + off=1/2/4/8 网格）；两次失败用例的 traceback 分别落在 `workloads/rope.py:54` 与 `ops/rope/rope.py:166` | 同一用例在**未被污染的新进程**中单独复跑通过、在同一 pytest 进程里只有首个失败是真的 | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 | `references/migration-diagnostics.md`（错误归因顺序）+ `tileops.get_device_backend` 类测试约定 |

### Transferable Lessons（可迁移教训）

- **NPU kernel 的输入必须做基址对齐归一化**：`contiguous()` 不消除 `storage_offset`，`torch.empty(n+k)[k:]` 这类连续视图到 kernel 手里可能只有 2-6 B 对齐，950PR 上会以 ACL 507035 直接失败。集成期在 wrapper 里按 `data_ptr() % 16` 判一次、只对未对齐输入 `clone()`，是零语义代价的通用做法。
- **507035 不是「这里错了」而是「之前有异步错误」**：它在后续任一 acl 调用处抛出，且一次失败会污染整个进程的 NPU 上下文。定位时必须每格一个独立进程，先跑「纯 torch 对照」排除后端限制，再跑「对齐对照」排除输入形状/参数问题。
- **集成 smoke 失败先读聚合 `__init__.py` 的 `# [warn] ... not found in integrated modules`**：Stage 3 迁移把 GPU 侧模块级 helper（如 `_head_units`）折进 factory 时，wrapper 的旧 import 名单不再成立；优先在 wrapper 侧本地补齐或收敛 import，而不是往集成 kernel 里加回 helper（会被下一次集成覆盖）。
- **集成期只改胶水，kernel 与 DESIGN.md 保持与 Stage 3 产物逐字节一致**（md5 复核），这样 Stage 5 的每次修复都能用「同一 kernel + 不同 wrapper」二分，也让 Stage 4 拿到的基线可溯源。
- **`status=passed` 要三样一起看**：`summary.correctness_passed`、`summary.benchmark_passed`、`invalid_profile_count`；`report.md` 的 Ratio 只是参考（本次 decode 两例 4.1 %-4.8 % 是 launch 地板，不代表 kernel 缺陷）。
- **`ascend_mode` 声明位置要按门禁口径放**：写成 `AnnAssign`（`ascend_mode: Optional[str] = None`）或写在 `Kernel` 的非直接子类上，门禁都会认为「没有声明」（它只扫直接继承 `Kernel` 的 class body 里的 `ast.Assign` 常量）；一个 wrapper 有多个变体 subclass 时，把 `ascend_mode` 放在那个直接继承 `Kernel` 的基类上，变体继承即可。
- **门禁 `S5-REPORT-STALE` 以 mtime 判新旧**：wrapper 改一个注释也会让上一轮 report 过期并强制整轮重跑，所以「改胶水」的批次要一次改完再跑 report，别边改边跑。

## Stage 4 (perf) Round 11 Retrospective — L2 hints + step tuning — 2026-12-28

任务目录：`examples/rope_perf11/perf_opt/`（opt_log.md、RoPEFwdOp.py、cand_*.py、results/、experiments/）。
交付件 sha256 `04a2cddb…`（基线 `9d97a054…`），7 例算术平均 MBU 68.428% → **94.464%**（5 rep 中位；3 rep v2 = 95.050%）。

### Skill Flow Issues

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| Perf-flow | 用 `msopprof` 做多 case 批量测量时，`bench_one.py` 只接受单个 workload，全 7 例手工重复调用易漏 case / 口径不一致；本轮补了 `measure_all.py`（复用 `bench_one.run_capture`，每 case 多次取中位，汇总算术平均 MBU） | `examples/rope_perf11/perf_opt/experiments/measure_all.py` | 把 `measure_all.py` 升格为 Stage 4 通用工具，并在 workflow.md 给出「多 case 算术平均 MBU」的标准脚本 | R |
| Perf-flow | 团队经验「L2 写提示要成对加读流提示」在 RoPE 上单独复测成立：只 store 83.07%、只 load 68.71%（≈基线）、组合 90.12%；如果只按单变量扫描省事只加 store，会误判「没到 90% 是算子问题」 | `results/{base,store_only,load_only,cand_l2}.json` | 在 `pattern-library` 的 perf 条目里把「L2 hint 必须成对 A/B」写成默认检查项 | D |
| Perf-flow | 调参候选按「目标 workload 单独跑 reps=3~5」比全 7 例快约 5–7×（全 7 例 3 rep ≈ 4–5 分钟），但小 case（phi 7 µs）噪声 ±3–5% 必须 ≥5 rep 且与同期参照臂对比；本轮 `cand_ilv_s4` 在 3 rep 时看似 −4.5%，5 rep 后是 +2.6% 回退，被否 | `results/{ref_ilv,ilv_ref,ilvs4}.json` | Stage 4 skill 的噪声门槛按 case 时延分档：<10 µs 取 ≥5 rep 且配同会话参照臂 | R |

### Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp | target_doc |
|---|---|---|---|---|---|
| **`T.copy` 的 `l2_cache_ctrl` 对 UB→GM store 与 GM→UB load 都生效**：RoPE `side` 宏给输入 `NOTALLOC_KEEP`（→`asc_load_l2_cache_mode>(4)`）+ 输出 `WBH_FV`（→`asc_store_l2_cache_mode>(8)`），单改两行即把 prefill-4k 58→42 µs、b2-2k 114.5→72.8 µs、gptj 45→34.5 µs（7 例均值 68.4→90.1% MBU） | `examples/rope_perf11/perf_opt/results/{base,cand_l2,store_only,load_only}.json`；生成码 `examples/rope_perf11/perf_opt/profiles/src/{baseline,cand_l2}_llama3-8b-prefill-4k-bfloat16.cce` | `cd examples/rope_perf11 && source perf_opt/env.sh && $PY perf_opt/experiments/measure_all.py --module $PWD/perf_opt/RoPEFwdOp.py --reps 5 --out-root /tmp/rope --tag final --json /tmp/rope_final.json` | tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 1 卡 | `.agents/skills/tilelang-op-optimize/references/pattern-library.md`（memory 类：L2 成对提示） |
| **小调用 decode 的 block 不足可由 `_STEP_PRE_SMALL` 直接解决**：16→8→4 使 decode-b64 5.87→4.55→3.93 µs（MBU 14→21%），2 因每块行数过少退回 5.84；`_STEP_PRE_SMALL` 不影响 prefill（tokens≥384 用 `_STEP_PRE`） | `results/{base,dec8,dec4,dec3,dec2}.json` | 同上（`--workloads llama3-8b-decode-b64-bfloat16 --reps 5` 对比 `cand_dec_small4.py`） | 同上 | `examples/rope_perf11/perf_opt/opt_log.md` §5 |
| **phi-2（7 µs）的 `_BT_SHIFT` 6→3 有可测收益**（5 rep 7.64→7.30 µs，MBU 83.8→87.7%）；`_BT_SHIFT=9`、`_NUM_STAGES=2` 回退 ⇒ round 10 「phi 只差 0.13 µs 到 90%、全是噪声」的结论在换了 L2 提示基线后不再成立，小 case 结论要在新基线上重测 | `results/{phi_ref,phi_bt3,phi_bt9,phi_st2}.json` | 同上（`--workloads phi-2-query-only-bfloat16 --reps 5`） | 同上 | `examples/rope_perf11/perf_opt/opt_log.md` §5 |
| **算术平均 MBU 口径 vs 逐 case 90% 会给出相反结论**：本轮 7 例算数平均 94.46% ≥90%，但逐 case 只有 4/7（decode 21.6/19.0%、phi 88.1%）；报数必须注明「7 例等权算术平均」与「逐 case 达标数」两行 | `results/final_snapshot.json`（`met_90_count: 4`, `mbu_pct_arithmetic_mean: 94.464`） | `python3 -c "import json; d=json.load(open('examples/rope_perf11/perf_opt/results/final_snapshot.json')); print(d['mbu_pct_arithmetic_mean'], d['met_90_count'])"` | — | `docs/950pr-迁移优化总结报告.md` §1.3 / Stage 4 报告模板 |

### Transferable Lessons（可迁移教训）

- **L2 提示按「成对」验证**：store `WBH_FV` 让写回被 L2 吸收，load `NOTALLOC_KEEP` 让输入流不挤占 write-back 的 L2 行；单臂只加一半会把收益低估到 68–83%，从而否定一个有效杠杆。
- **小 case 的调参阈值（5 rep + 同会话参照臂）不可省**：3 rep 下 `_STEP_ILV=4` 看似 −4.5%，5 rep 变 +2.6% 回退；`_BT_SHIFT=3` 则 5 rep 稳定 −4.5%。
- **tile/step 常量要按「路径」逐个隔离**：RoPE 有 4 条路径共用同一 factory（16-bit NeoX prefill/decode 双变体、fp32 wide、small-half phi、interleaved gptj），改一个常量只影响对应几何；逐路径 reps=5 单测比一次全 7 例快且能定位收益来源。
- **`declared_bytes` 必须与 manifest roofline 一致**（`2*(q+k)+tokens*position_itemsize`），否则 MBU 会与 `perf.json` 差出几个点；本轮先反推核对再定口径。
- **本地无锁频口径的 `msopprof` 与正式 production report 会差 ±2–5%**（phi 基线 7.26 vs 7.92），要注明证据等级并在正式锁频环境回填。
