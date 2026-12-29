# SharedExpertMLPFwdOp — Stage 4 Round 10: MIX Mega-Kernel 原型与 M=1 融合实测（无采纳）

**Task dir** `examples/shared_expert_mlp_perf10` · **基线 = 交付件** `_baseline_r8.py` = `cand_k2.py`
sha256 `430e39c6720ae645b18aeead5292ace9485cb7e77ff525245a8706fc8e46f092`。
本轮完成：decode MIX mega-kernel（glm45-t32 原型 + ds-v3-t32 配置筛查）与 kimi-t1 M=1 融合 `silu_mul`。
**结论：无新候选被采纳（交付件保持 `430e39c6…`，MBU 4 例均值 88.354% 不变）**，原因见下。

---

## R10.1 工具链确认：patched TileLang（ScopedMix）可用，但不在 stock venv

- `/workspace/lvpanhao/advanced_compiler_agent/tilelang-built-install` 具备 `ScopedMixExtractCube/Stitch`
  （上游 v0.1.15 + `scoped_mix.cc` 补丁）；stock `venv-ascend950` 的 tilelang 0.1.15 没有这些 pass。
- 实测：`moe_opt/scoped_mix_verify.py` probe_a（T.Cube 自动 pipelined gemm + T.Vector 手工）与
  probe_b（mode0 AIC/AIV 全核屏障 + mode2 AIC↔AIV 配对 flags）均编译运行通过（rel ~1e-6）。
- 用该 patched build 编译的普通路径（cand_k2）全部精度用例也通过，但**交付件不能依赖绝对路径的本地
  patched 构建**（stock 环境会失败）；若要用于交付必须把编译器补丁纳入正式工具链。

## R10.2 glm45-t32 MIX Mega-Kernel（`cand_mega.py`）— 正确但收益只有 −2.1%

实现（`_build_decode_mega` + `_mega_plan`）：
- grid=28；`T.Cube()`：Phase1 `if bid<24` 算 gate/up 两个 L0C（bm32×bn64，bk512 ns2）→ fixpipe 写 RAW
  `[m, 2S+bn]`（WBH_FV）→ mode2 set flag0；`T.ascend_cross_core_wait_flag(2,"PIPE_MTE2",1)` 等 AIV；
  Phase2 `if bid<27` 读 ACT（L2 热）与 Wdown（bn192 bk128 ns3）→ fixpipe OUT（WBH_FV）。
- `T.Vector()`：Phase1 `if bid<24` wait flag0 → 读 RAW gate/up（每 subblock 16 行）→ 手工 `MTE2_V`/`V_MTE3`
  → SimdVF 门控（SFU ftz_true）→ 写 ACT；所有块（含 24..27 空闲块）执行
  `set/wait_flag(0,"PIPE_MTE3",14)` AIV 全核屏障 → `set_flag(2,"PIPE_MTE3",1)` 通知配对 AIC。
- 校验：`--level all` `[PRECISION_PASS]`（105 s）；20 轮随机数据压力全部通过（rel ≤1e-2，bf16 ulp 级）。

实测（同会话交替 A/B，2 轮×2 rep，4 样本中位）：

| workload | base (cand_k2) | cand_mega | Δ | base MBU / cand MBU（同会话） |
|---|---:|---:|---:|---:|
| glm45-t32 | 36.807 µs | **36.040 µs** | **−2.09%（−0.77 µs）** | 81.236% → **82.966%** |

样本 base `[36.13, 36.51, 37.11, 37.11]`；cand `[35.68, 35.91, 36.17, 36.42]`。
- **为何远小于预测的 3 µs**：T_op 是各 kernel `Task Duration` 之和，**不含 launch 间空隙**；mega 只省掉第二次
  kernel 的入口 prologue（<1 µs），但两阶段仍各自 cold-start 流水线（ramp 仍在），外加 RAW 写/读
  （~393 KB L2）、门控 Vector 串行（每块完成后）+ mode0/mode2 屏障，把大部分节省抵消，净收益仅 ~0.8 µs。
- 决策：不采纳（收益小，且依赖 stock 之外的 patched TileLang 构建）。

## R10.3 ds-v3-t32 Mega-Kernel — 全部配置更慢（❌）

L1 组合预算限制：阶段1 (32+160)*512*2*2=393,216 B + 阶段2 (32+256)*128*2*ns2；当 ns2=3 时合计 614,400 > 524,288，
`_mega_plan` 自动压 stage 或改 bk：

| 配置 | bf16 T_op | fp16 T_op | 对比 round8 (63.48 / 62.96) |
|---|---:|---:|---|
| mega 默认（ns1=2, ns2=1） | 67.979 | 69.523 | 明显更慢（down ns=1 失去流水） |
| `gu_ns=1`（ns1=1, ns2=3） | 64.267 | — | 更慢（gate_up ns=1） |
| `gu_bk=256`（ns1=2, bk1=256, ns2=3） | 63.718 | — | 仍慢 ~0.2–0.8 µs |

`cand_k2` 的分离两 kernel（gate_up bk512 ns2 + down ns3）已是当前最优；mega 的 L1 冲突代价大于 ramp 节省。

## R10.4 kimi-k2-t1 M=1 融合 `silu_mul`（`cand_m1.py`）— ❌ 明显变慢

实现：`_m1_gu_plan` 选 bn=224,bk=256,ns=2（nt=83=2×28+27 persistent）；`_build_m1_fused` 用 block_m=16
内部 act pad 16 行（A 只拷第 0 行，OUT 16 行）→ fused gate/up + 门控；down 以 m=16 运行，forward 返回 `out16[0:1]`。
stock tilelang 下编译并运行正确（冒烟通过），但实测：

| 项 | round8（unfused gate_up + silu_mul + down） | cand_m1 |
|---|---:|---:|
| kernel 分解 | gate_up 340.0 + silu_mul 3.7 + down 175.6 | gate_up_m1 **444.1** + down 175.7 |
| T_op | **520.229 µs** | **619.805 µs（+19.1%）** |

- 原因：融合 epilogue（`dual_copy` L0C→UB + SimdVF 门控 + `dual_copy` 写回）是**每 tile 一次**；
  kimi-t1 S=18432、bn=224 共 **83 个 tile**，每 tile epilogue/drain 约 1.2 µs → ~100 µs，远超去掉的
  `silu_mul` 3.7 µs。unfused 路径把 18432 列一次在单独 silu_mul kernel 里做完（3.7 µs）反而更优。

## R10.5 结论与限制

- 本轮无采纳；交付件保持 `430e39c6…`，MBU 受限 4 例平均 **88.354%**（t1 95.241 / t32-bf16 87.624 /
  t32-fp16 88.346 / glm45 82.204），全 6 例算术平均 MFU 36.874% / MBU 68.368%。
- 关键认知：
  1. **mega-kernel 不会自动提速**：在 Task Duration 求和的度量下，launch gap 本就不计数；只有能把阶段 2 的
     流水启动/权重预取与阶段 1 重叠才有实质收益，而本算子的 gate_up 阶段已把 HBM 打满（1.3–1.4 TB/s），
     无空闲带宽可提前拉 Wdown。
  2. M=1 融合不适合大 N（83 tile × 每 tile epilogue 开销），只适合 tile 数少的形状；silu_mul 独立 kernel
     对 kimi-t1 很便宜（3.7 µs）。
  3. ScopedMix 补丁构建不在 stock venv，mega 路径若要交付必须先合入正式编译器。
- 证据：`results/final_snapshot.json`（round10_probe）、`results/summaries/**`、`experiments/`（cand_mega/cand_m1/
  mega 原型与脚本）；交付侧 `perf/opt_log.md`（Round 10）、`perf/local_20261228/round10_mega_probe.json`。
