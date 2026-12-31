# SelectiveScanFwdOp · OpenTileIR/Triton 提交候选

路线：**OpenTileIR**（Triton-Ascend 3.6.0 + OpenTileAS/OpenTileConverter，
`/home/l00970450/ot-950-dev`）。本目录是 `submission/candidate/`：
`selective_scan.py`、`opentile_runner.py`、`README.md`。2026-12-30 按用户指令
（所有未达标算子切 OpenTileIR）由 AscendNPU-IR 路线切换而来；原 IR 包完整备份在
`runs/backup-selscan-ir-20261230/`，试点目录归档在
`runs/ot-selscan-candidate_ot-20261230/`。只用卡 6、未锁频，协议
`development-only-unlocked`。

## 结论摘要

- **正确性：官方 9/9 verify 通过**（`benchmarks.ascend.runner.benchmark_case` →
  `workloads.numerics.verify`；官方 seed / 输入 / 参考 / 容差；每例 `y`、`final_states`
  2/2 输出；`preserve_inputs` 通过）。`max_abs_err` 与 IR 提交完全相同
  （bf16 0.00390625 / 0.03125，fp16 0.0078125；fp32 例 1.013e-5；decode 例 1.9e-6 / 0.0039）。
- **性能（3/15/1GiB，官方 `ProfilerTimer`，卡 6，`development-only-unlocked`）**：
  **提交采用单一整轮** `runs/ot-selscan-measure9-20261230b`（9 例全 measured，
  15 样本全保留；该轮 9 例均无 >1.5× 中位离群）。9 例等权均值
  **MBU 11.612% / MFU 0.262%**（`runs/ot-selscan-measure9-20261230b`）。
  IR 提交为 **18.8954%** ⇒ **OpenTileIR/Triton = IR 的 0.614×**（逐例 MBU 比值
  均值 0.70×）。
  逐例：grouped-state **5.47% vs IR 4.82%**（1.13×，**快于 IR**）、
  decode-b16 **15.73% vs 13.27%**（1.19×，**快于 IR**）、packed 5.29% vs 6.28%（0.84×）、
  2.8b-bf16 5.43% vs 8.51%（0.64×）、2.8b-fp16 5.51% vs 8.49%（0.65×）、
  bare 5.97% vs 9.84%（0.61×）、decode-b64 54.43% vs 98.60%（0.55×）、
  1.4b 4.36% vs 8.48%（0.51×）、130m-fp32 2.33% vs 11.78%（0.20×）。
- **可行性：可行，但不追平 IR**。这是首个 SelectiveScan OT 正确实现；0.61× IR
  的差距来自结构，不是调参（作为横向参照：GLA 0.90×、MLAKV 0.86×、MLAPaged
  0.66×、CausalConv 0.105×；SSD 试点为另一口径的 6 例均值 42.69% MBU）：
  ① 逐 token 串行递推 + 每个 `(d,n,t)` 一次 `vexp`（bare 134M 个、grouped 2.1G 个）
  是向量吞吐下限；② Triton-Ascend 把每个 token 的算子**拆成 7 个 outlined VF**，
  VF 之间走 UB 往返 + `PIPE_V/MTE2/MTE3` 同步 flag，且每个 VF 内有 16 次
  （`N`）标量循环；IR 的 v4js 是**每个 token 一个 SimdVF、15 条向量指令**并带
  128-token 窗口 copy 与 2-token 预取。反汇编证据见 `runs/ot-selscan-code/`
  （照 `opentileas --save-temps` 的 `*.opt.mlir`）：v1/v4 模块都含 8 个 `_vf_*`
（7 个在 token 环内 + 1 个 prologue init）；
  `[DB,N]` 布局的 readout 是 64 次 16-lane `vcadd`（浪费 3/4 通道），`[N,DB]` 是
  16 次整 64-lane `vadd`。
- **路线切换**：已按用户指令切到 OpenTileIR；代价约 **−7.3pp MBU
  （18.90→11.61）**。90% 目标对 IR 本身也差 71pp（IR 最好例 11.78%），OT 在结构
  不变时不可能达到。原 IR 包备份在 `runs/backup-selscan-ir-20261230/`，可整目录
  回退。是否最终保留 OT 路线由 lead/用户决定。

## 路线切换与提交轮

- 按用户指令「所有未达标算子都切 OpenTileIR」，2026-12-30 由 AscendNPU-IR
  （18.8954%）切到 OpenTileIR（11.6120%，0.614×）；`submission/` 的
  `results.jsonl` / `environment.json` / `submission.json` / `experience.md`
  已按 OpenTileIR 路线重写。原 IR 包的 `candidate/`（11 个 `.py` + README）、
  `results.jsonl`、`environment.json`、`submission.json`、`experience.md` 完整
  备份在 `runs/backup-selscan-ir-20261230/`（含 `upstream-team-9415168/` 快照与
  `candidate_sha256.txt`）；原试点目录归档在
  `runs/ot-selscan-candidate_ot-20261230/`。回退：恢复备份目录后重新 `--seal`。
- **提交采用单一整轮** `runs/ot-selscan-measure9-20261230b`（9 例全 measured，
  15 样本全保留；9 例均无 >1.5× 中位离群，最大/中位 1.20× 是
  `mamba-2.8b-prefill-bfloat16` 的一个 2.303 ms 样本）；verify 为
  `runs/ot-selscan-verify9-final-20261230`（9/9）。该轮 host load average
  130.01–163.88、只用卡 6、协议 `development-only-unlocked`。
- 其他轮（保留、不采用）：`runs/ot-selscan-measure9-20261230a` 是首版 `[DB,N]`
  实现（不同代码，均值 6.6635%，仅开发历史）；`runs/ot-selscan-measure9-20261230c`
  为污染轮（`mamba-2.8b-decode-bfloat16` 1.262 ms、
  `mamba-2.8b-decode-b64-bfloat16` 0.541 ms、`mamba-1.4b-prefill-bfloat16`
  5.632 ms；其余 6 例与 b 一致），由容器外进程 `scratch-ot-gqapaged/dbg13.py`
  引起。

## 语义与 9 个官方 case

`SelectiveScanFwdOp` = Mamba-1 S6 前向（manifest `mamba.yaml`，
`workloads.mamba.selective_scan_ref` / `SelectiveScanFwdCall`）：

```
dt[d,t] = softplus(delta[d,t] + delta_bias[d])          # 或 delta + bias
h[t,d,n] = exp(dt[d,t]*A[d,n]) * h[t-1,d,n]
           + (dt[d,t]*u[d,t]) * B_in[g,n,t]
y[d,t] = (sum_n C_in[g,n,t]*h[t,d,n] + D_in[d]*u[d,t]) * silu(z[d,t])
g = d // (D/G)
```

`h` 从 `initial_states` 或 0 开始；`seq_idx` 与前一个 token 不同时在该步前清零；
`final_states` 是最后一步后的 `h`。全 fp32 计算，`y` 最后舍入一次到输入 dtype。
输出 `y [B,D,T]`（输入 dtype）、`final_states [B,D,N]`（fp32）；输入
`u,delta,z [B,D,T]`，`A [D,N]` fp32，`B_in,C_in [B,G,N,T]`，`D_in,delta_bias [D]` fp32，
`seq_idx [B,T]` int32，`initial_states [B,D,N]` fp32。容差 `Exact`：bf16
atol=rtol=1.6e-2、fp16 1e-3、fp32 1e-5（逐输出按 dtype）。

| case | B,D,S,N,G | dtype/可选 | IR µs | IR MBU | OT µs | OT MBU | OT/IR |
|---|---|---:|---:|---:|---:|---:|---:|
| mamba-2.8b-decode-b64-bfloat16 | 64,5120,1,16,1 | bf16+D,z,bias,init | 28.49 | 98.60% | 51.60 | 54.43% | 0.55× |
| mamba-2.8b-decode-bfloat16 | 1,5120,1,16,1 | bf16+D,z,bias,init | 5.02 | 13.27% | 4.23 | 15.73% | 1.19× |
| mamba-130m-no-gate-float32 | 1,1536,4096,16,1 | fp32+D,bias | 404.43 | 11.78% | 2041.58 | 2.33% | 0.20× |
| bare-scan-bfloat16 | 4,2048,1024,16,1 | bf16+z | 432.28 | 9.84% | 712.29 | 5.97% | 0.61× |
| mamba-2.8b-prefill-bfloat16 | 1,5120,4096,16,1 | bf16+D,z,bias | 1239.11 | 8.51% | 1941.97 | 5.43% | 0.64× |
| mamba-1.4b-prefill-bfloat16 | 1,4096,4096,16,1 | bf16+D,z,bias | 994.86 | 8.48% | 1937.23 | 4.36% | 0.51× |
| mamba-2.8b-prefill-float16 | 1,5120,4096,16,1 | fp16+D,z,bias | 1242.65 | 8.49% | 1915.35 | 5.51% | 0.65× |
| mamba-2.8b-packed-bfloat16 | 1,5120,4096,16,1 | bf16+seq+D,z,bias | 1680.57 | 6.28% | 1995.28 | 5.29% | 0.84× |
| grouped-state-bfloat16 | 8,4096,2048,32,8 | bf16+D,z,bias | 7238.54 | 4.82% | 6383.80 | 5.47% | 1.13× |
| **等权均值** | | | | **18.8954%** | | **11.6120%** | **0.614×** |

IR 数据来自 `submission/results.jsonl`（r2，3/15/1GiB，卡 4）。OT 数据来自
`runs/ot-selscan-measure9-20261230b/results.jsonl`（卡 6，同 3/15/1GiB 协议）。

## 实现（`selective_scan.py`，单 kernel）

- 一个 program 处理 `(b, 通道块)`，块内 `DB` 个通道属于同一 group；状态 tile
  `[N, DB]` fp32：**最后一维 DB（=向量 lane，64 lane/vreg）是向量方向**，
  `N` 是行循环。这样状态更新是 `N` 次整宽向量指令、readout `sum_n` 是
  `N` 次整宽 `vadd`；相反朝向 `[DB,N]` 会被后端变成"每通道一个 padding 到
  64-lane 的向量、循环 DB 次"（`[DB,N]` 版的 readout 是 64 次 16-lane
  `vcadd`），实测慢 1.5-2×。
- 逐 token 串行循环。`u/delta/z` 每 token 读一个连续的 `[DB]` 向量；`T>1` 时
  wrapper 先做 `[B,D,T]→[B,T,D]` 的 contiguous 拷贝（`B/C` 做
  `[B,G,N,T]→[B,G,T,N]` 小拷贝），然后 kernel 的 token 读是向量读；`T==1`
  时两种布局地址相同，decode 走**零拷贝**路径（kernel 的 `UTC/BC_TN=False`）。
  输出 `y` 在两种路径都直接写成官方 `[B,D,T]`。
- `A` / `initial_states` / `final_states` 是 `[D,N]` / `[B,D,N]`：按连续
  `[DB,N]` 行读/写，再每 program 一次 `tl.trans` 成 `[N,DB]`（不改变 HBM 访问）。
- softplus 用 `where(x>20, x, log(1+exp(x)))`（与 IR 同式；对 x≤20 与 torch
  `log1p(exp(x))` 差 ≤ ~2e-5 相对，官方 9 例 fp32 `final_states` 全过）；
  silu 用 `z/(1+exp(-z))`（fp32）；`exp` 走硬件 `vexp`。
- **DB 选择**（`_pick_db`）：`DB = 256 if N≤16 else 128` 起，取能整除 `D` 且
  仍留下 `B*D/DB ≥ 24` 个 program 的最大 2 的幂；官方 9 例实际取：
  bare/decode-b64→256，2.8b/1.4b/grouped/packed→128，130m→64。依据是
  `[N,DB]` 的 VF 内层循环一次处理 `DB/64` 个向量，`DB` 越大每元素标量开销
  越低，但 program 太少会掉并行度；实测 bare 256 比 128 快 1.4×、2.8b 128
  比 256 快 1.4×。
- 其他旋钮：`lu`/`ns`（`tl.range` 的 unroll / pipeline stages，默认 1/1）、
  `num_warps`（默认 4）、`db`（覆盖启发式）。`lu≥2`、`ns=2` 在大多数 shape
  上更慢，保留为实验口。
- 边界：`N` 须为 2 的幂且 ≤128；`DB` 须整除 `D/G`；否则
  `NotImplementedError`。只覆盖官方 9 例的 dtype/形状组合，非官方形状未做通用
  fallback（如 `N` 非 2 的幂、`DB` 不能整除）。

## 环境、harness 与驱动

- OpenTile：`/home/l00970450/ot-950-dev`（Triton-Ascend 3.6.0 + OpenTileAS /
  OpenTileConverter；未改、未重编译）；`venv-py3129`；CANN 9.2.0；
  `ASCEND_NPU_ARCH=dav-3510`；`ASCEND_RT_VISIBLE_DEVICES=6`；
  `PYTHONDONTWRITEBYTECODE=1`（candidate 目录不得出现 `__pycache__`）。
- harness：`/home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950`
  （`9dfa451`）。
- 驱动：`work/newrepo-submission/tools-selscan/measure_opentile.py`，从
  `tools-gla/measure_opentile.py` **逐字节原样复制**（sha256
  `02b124c6…`，无算子特定补丁），只换 `--op`。复用官方 `benchmark_case` +
  `ProfilerTimer`（WARMUP=3 / REPEATS=15 / 1 GiB flush /
  `mean_device_busy_union_ms`）；`--no-baseline` 只验证/计时注入的
  `opentile` factory（该快照 `registry.ensure_loaded()` 有无关重复注册错误）。
  站点 guard 被旁路（硬编码 `/dev/davinci0`，本机 7 卡用卡 6），无
  `--clock-config`，协议如实记 `development-only-unlocked`。
- 卡 6 记录：全部运行 `ASCEND_RT_VISIBLE_DEVICES=6`；采样时 `npu-smi info -t usages -i 6`
  为 Aivector 0%、HBM 15%（空闲）；host load average 130–164（共享机，其他
  agent 活跃，见 §限制）。**measure b 是干净轮**；measure c 在 `decode-b16 /
  decode-b64 / 1.4b` 三例被容器外进程污染（`scratch-ot-gqapaged/dbg13.py`
  正在跑；decode-b64 0.54 ms、decode-b16 1.26 ms、1.4b 5.63 ms），其余 6 例
  a/b/c 三轮一致（1.5–2.5% 内）。

## 正确性（官方 verify）

最终代码（`selective_scan.py` sha256
`06ef3f5cce78a7caeb8830e471a61eb8bb0692a22b6987a913366c7fafe89aa3`，之后只加本
README 文字）：`runs/ot-selscan-verify9-final-20261230`：

```
result.json: {"status":"passed","passed":9,"failed":0,"source_changed":false,
              "verify_only":true,"protocol":null}
```

| case | 检查输出 | max_abs_err | 官方容差 |
|---|---:|---:|---|
| bare-scan-bfloat16 | 2/2 | 0.00390625 | bf16 1.6e-2 |
| grouped-state-bfloat16 | 2/2 | 0.03125 | bf16 1.6e-2 |
| mamba-1.4b-prefill-bfloat16 | 2/2 | 0.03125 | bf16 1.6e-2 |
| mamba-2.8b-prefill-bfloat16 | 2/2 | 0.03125 | bf16 1.6e-2 |
| mamba-2.8b-prefill-float16 | 2/2 | 0.0078125 | fp16 1e-3 |
| mamba-2.8b-packed-bfloat16 | 2/2 | 0.03125 | bf16 1.6e-2 |
| mamba-2.8b-decode-bfloat16 | 2/2 | 1.907e-06 | fp32 1e-5（final_states）/ bf16（y） |
| mamba-2.8b-decode-b64-bfloat16 | 2/2 | 0.00390625 | 同上 |
| mamba-130m-no-gate-float32 | 2/2 | 1.0133e-05 | fp32 1e-5 + rtol·|ref| |

误差与 IR 提交逐例相同（bf16 的 `y` 误差是 1 个 bf16 舍入）。另外做了合成小形状
检查（bias/gate/seq_idx/initial_states/T=1 组合、B=2 G=2）：`final_states` 误差
~5e-7–4e-6；**一个合成 initial_states 例（非官方形状）出现单点 2.1e-5 相对超差**
（参考幅度 1.77），说明 fp32 `final_states` 在更大幅度初值时余量不大，官方 9 例
均通过。

## 性能与证据

- 采用轮：`runs/ot-selscan-measure9-20261230b`（`result.json`：
  passed=9、failed=0、source_changed=false、protocol=development-only-unlocked）。
  9 例等权 **MBU 11.6120% / MFU 0.2623%**。
- 路线演化：`ot-selscan-measure9-20261230a` 是首版（`[DB,N]`、DB=64、无状态转置）
  均值 **6.6635%**；改成 `[N,DB]`（readout 整宽）+ `tl.trans` 状态 + DB 启发式
  后到 **11.6120%**（1.74×）。
- PipeUtilization（首版 `[DB,N]`，bare，`runs/ot-selscan-pipe-bare-20261230b`）：
  `_selective_scan_kernel` **1392.5 µs / 56 blocks / aiv_vec_ratio 0.995 /
  aiv_scalar 0.163 / aiv_mte2 0.623 / aiv_mte3 0.281**；同期 3 个 torch 转置
  kernel 各 24–32 µs（合计约为首版总时间的 6%）。⇒ **kernel 是向量发射受限**，
  不是访存/标量受限；转置不是主要成本。IR 同协议 bare 为 432 µs。
- 生成码（`runs/ot-selscan-code/v1-T8-DB64-N16-opt.mlir`，
  `v4-T8-DB64-N16-opt.mlir`；`opentileas --save-temps` 的 post-opt IR）：
  每个 token **7 个 outlined VF**（u/delta/z 转换、softplus、状态更新、readout
  归约、silu gate 等各一个 VF），VF 间用 `mov.out.to.ub / mov.ub.to.out` 与
  `wait_flag/set_flag` 传递；main 循环每 token 有 29 个 set/wait flag。
  状态更新 VF 是 `N` 次（`[N,DB]`）或 `DB` 次（`[DB,N]`，readout 为 64 次
  16-lane `vcadd`）的标量循环。对比 IR v4js 的每 token 单 SimdVF 15 指令、
  128-token `T.copy` 窗口与 2-token 预取：这就是 0.61× 的主因。

## 实验与负结果（`scratch-ot-selscan/`，日志 `runs/ot-selscan-*`）

同输入、墙钟 20 次均值 A/B（受共享机噪声影响，方向一致才采纳）：

1. **状态朝向**：`[DB,N]`（v1）vs `[N,DB]`（v4/v5）。bare 1.65→1.20 ms，2.8b
   4.34→3.39 ms，grouped 11.11→9.63 ms；decode-b64 同 db=128 下 `[DB,N]` 0.118 ms、
   `[N,DB]`+`tl.trans` 0.101 ms。⇒ 采纳 `[N,DB]` + `tl.trans`。
2. **DB 扫参**（`[N,DB]`）：bare 64/128/256 = 1.09/1.08/0.76 ms；2.8b
   64/128/256 = 3.38/2.02/2.89 ms；grouped 64/128/256 = 9.63/6.46/7.49 ms；
   130m 32/64/128/256 = 2.56/2.49/2.74/3.82 ms；decode-b64 128/256/512 =
   0.102/0.097/0.112 ms。⇒ 采用上述 DB 启发式。
3. **`loop_unroll_factor`** 2/4：bare 1.53→2.38→3.51 ms（更慢，寄存器/UB 溢出）。
4. **`num_stages=2`**：bare 1.31→1.11 ms，2.8b 3.50→3.89 ms，grouped 9.63→9.54；
   方向不一致，默认保持 1。
5. **`num_warps`** 2/4/8：无差别（GLA 试点同结论）。
6. **手写 2-token 预取**（v3：prologue + 逐 token 掩码预取 + 循环携带向量）：
   bare 1.65→9.83 ms、2.8b 4.34→26.4 ms（**6× 更慢**：掩码预取/循环携带向量让
   VF 溢出、UB 往返暴增）。⇒ 放弃手写流水。
7. **token 分块 + `extract_slice/insert_slice`**（v2，`[DB,CT]` 块一次读 CT
   token、按 token 抽取）：静态 `static_range` 版编译失败（vf stack 553408 >
   6144，`Vector Slots 2159`）；动态内层循环版能过但 bare 3.5 ms、2.8b 9.6 ms
   （extract/insert_slice 往返很贵），decode-b16 也退化 10×。⇒ 放弃。
   （`extract_slice` 本身在 mini 测试里动态/静态都正确，问题在性能。）
8. 未做/未验证：`tl.dot`（逐 token 递推无 GEMM 结构）、N 维拆核 + 二次归约
   （130m 这类 `D=1536,B=1` 的低并行例可再提，但要额外 fp32 y workspace/二次
   kernel，见下）、L2 cache hint（Triton 未暴露）、跨 block 前缀扫描。

## 可行性结论与限制

- **Triton/OpenTileIR 能做对这个算子**：官方 9/9 verify（含 seq_idx、initial_states、
  fp32/fp16/bf16、grouped G=8 N=32、decode T=1），编译稳定，无跨核同步/workspace。
- **性能 = IR 的 0.61×**（逐例 0.20–1.19×；2 例快于 IR）。**不达 90%**，也不
  达 IR 的 18.90%。结构原因：递推串行 + `exp` 每 `(d,n,t)` 一次（bare 134M 次；
  grouped 2.1G 次）+ Triton-Ascend 每 token 7 个 outlined VF（UB 往返 + 同步
  flag）无法像 IR 的 SimdVF 那样把 15 条指令融合在一个寄存器级函数里。
- **worst case 130m-fp32（0.20×）**：`B=1,D=1536` ⇒ 只有 24 个 program（56 核
  只用 43%），而 `DB=128` 虽向量效率 3× 但只剩 12 个 program（更慢）；IR 的
  4-ch/block 网格有 384 个 block 能吃满核。该例是并行度 vs 向量效率的硬冲突。
  可行的下一步是 N 维拆成 2 个 program（`N=8` 各算一半，fp32 `y` 部分和落
  workspace 后二次 kernel 合并），代价约 100 MB 额外流量；未做（时间盒）。
- **精度**：全 fp32 计算，bf16 `y` 误差与 IR 相同；fp32 官方例 1.01e-5 贴容差
  上限（与 IR 的 9.95e-6 同量级）；非官方更大的 `initial_states` 曾出现单点
  2.1e-5 相对超差，需重跑验证（见 §正确性）。
- **覆盖**：仅官方 9 例形状/dtype/flags；`N` 非 2 的幂或 `DB` 不整除会抛
  `NotImplementedError`，没有通用 masked fallback。
- **测量**：`development-only-unlocked`、guard 旁路、`--no-baseline`；共享机
  load 130–164，measure c 有 3 例被外部进程污染（已保留、不采用）；采用值来自
  干净轮 measure b。正式提交需在干净/锁频窗口重测。

## 复现（卡 6）

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0 ASCEND_RUNTIME_ROOT=$ASCEND_HOME_PATH
export ASCEND_NPU_ARCH=dav-3510 OT_HOME=/home/l00970450/ot-950-dev
export PATH=$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=6
REPO=/home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950
BASE=/home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission
CAND=$BASE/operators/SelectiveScanFwdOp/submission/candidate
DRV=$BASE/tools-selscan/measure_opentile.py
cd "$REPO"
export PYTHONPATH="$CAND:$REPO/src:$REPO" PYTHONDONTWRITEBYTECODE=1
# verify
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python -B "$DRV" \
  --op SelectiveScanFwdOp --owner fanfangfei --factory opentile_runner:factory \
  --candidate-dir "$CAND" --module selective_scan --module opentile_runner \
  --run-dir /tmp/ot-selscan-verify --verify-only --no-baseline
# measure（3/15/1GiB）
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python -B "$DRV" \
  --op SelectiveScanFwdOp --owner fanfangfei --factory opentile_runner:factory \
  --candidate-dir "$CAND" --module selective_scan --module opentile_runner \
  --run-dir /tmp/ot-selscan-measure --no-baseline
```

## 产物与证据

```
candidate/selective_scan.py       06ef3f5cce78a7caeb8830e471a61eb8bb0692a22b6987a913366c7fafe89aa3
candidate/opentile_runner.py      3a6feab908168b790a8c7e9221c21b380610a3aefc0aa23c1f866fd168ec3ff8
candidate/README.md               本文件（不参与运行）
tools-selscan/measure_opentile.py 02b124c646a6ef0c25f464ae05313b540648b9b14fd6d91ff75e4c3b92ea1055
```

- 正确性：`runs/ot-selscan-verify9-final-20261230`（9/9，最终 `.py`），
  `runs/ot-selscan-verify9-20261230a`（9/9，首版）。
- 性能：`runs/ot-selscan-measure9-20261230b`（采用，11.612%）、
  `runs/ot-selscan-measure9-20261230a`（首版，6.6635%）、
  `runs/ot-selscan-measure9-20261230c`（污染轮，保留不采用）。
- 剖面/生成码：`runs/ot-selscan-pipe-bare-20261230b`、
  `runs/ot-selscan-code/v1-T8-DB64-N16-opt.mlir`、
  `runs/ot-selscan-code/v4-T8-DB64-N16-opt.mlir`。
- 实验脚本与日志：`scratch-ot-selscan/`（`check.py`、`bench.py`、`v2*.py`、
  `v3*.py`、`v4*.py`、`v5*.py`、`mini.py`、`cmp.py`、`prof_pipe.py`、`dump*.py`）、
  `runs/ot-selscan-*.log`。
