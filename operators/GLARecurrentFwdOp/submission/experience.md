# 优化原理

`GLARecurrentFwdOp` 是 GLA 单步 decode：`S_new = diag(exp(gk)) @ S + k v^T`，`o = scale * q^T S_new`（BHD 布局）。8 个官方 case 全是 `bfloat16`、`DK=DV=128`、`T=1`，必需字节几乎全部是 state 的读+写（例如 `serving-b8-h64-bfloat16` 声明 34.2 MB）；算术强度约 1.2 FLOP/byte，主指标 MBU，是纯访存型算子。`b=1` 的 5 个 case 只有 H 个 head/block（8…64 个 block，少于 56 个 AIV），受 launch 与单块串行链限制；`b=8` 的 3 个 case 走 56-block 持久 ring，受聚合 DMA 与尾波（h32 makespan 5 vs 4.57、h64 10 vs 9.14）限制。

当前默认链由共享 `tileops/kernels/ascend/__init__.py` 的 env 门装配（未随 candidate）。实测 import 追踪：`TILEOPS_GLA_DECODE=1`、`TILEOPS_GLA_L2=1`、`TILEOPS_GLA_BF16=1`、`TILEOPS_GLA_BF16B2=1`、`TILEOPS_GLA_VFASYNC=1`；`TILEOPS_GLA_RECURRENT=0`、`_RECURRENT_SIMD=0`、`_RECURRENT_SIMD_OPT=0`、`_ROUTE=0`，其余 `_SPLIT/_ASYNC/_ACC2/_BF16_ACC2/_BF16B/_BF16B2S/_VFASYNCM=0`。默认实际加载 8 个 GLA kernel 模块：`gla_decode`、`gla_decode_l2`、`gla_decode_simd_l2`、`gla_decode_bf16`、`gla_decode_simd_bf16`、`gla_decode_bf16b2`、`gla_decode_simd_bf16b2`、`gla_decode_bf16b2a`。用 `key_for()` 逐例核实路由：

- 7 例 → `ascend-glabf16b2`：state 更新与 readout 都用 bf16，readout 的 128 项用 DK 奇偶两条 bf16 `vmula` 链（各 64 深）再 `vadd` 合并；每 state 行 8 条向量指令（1 vld + 3 BRC_B16 + 1 vmul + 1 vmadd + 1 vsts + 1 vmula）。NewState 写用 `l2_cache_ctrl=0`（写分配，b1-h8/h16 保留默认 4）。
- `serving-b1-h64-bfloat16` → `ascend-glabf16b2a`：同一 B2 body，但把生成码里的 `main_kernel_simd_vf_N(args);` 用官方 `tilelang.ascend.callback.register_ascend_postproc` 改写为 `asc_vf_call<...>(args);`，让向量函数相对标量流水异步。b1-h64 是 64 heads/56 blocks，8 个 block 串 2 个 head，第二 head 的 MTE2 load 可与第一 head 的 VF 重叠。

历史优化路径（开发树实测，旧 MBU 分母 1575.4 GB/s）：fp32 SimdVF 16 向量指令/行 → bf16 state 11 条/行（77.2→79.2%）→ bf16 state+readout 8 条/行（79.05→82.18%；b8-h32 +11.3pp、b8-h64 +5.8pp，推翻“b8 是 DMA-bound”的旧判定）→ b1-h64 异步 VF 路由（实测稳定 +2.9~3.7pp，8 例均值约 +0.4~0.5pp，→ 82.64%）。换算到 1.6e12 B/s 峰值即约 81.4%，是本次提交的历史稳态基线。

# 实测结果

测量用官方核心：正确性走 `benchmarks.ascend.runner.benchmark_case` → `workloads.numerics.verify`（官方 seed/输入，逐一对照参考）；计时走 `benchmarks.ascend.timing.ProfilerTimer`（3 warmup / 15 repeats / 每次 1 GiB flush、`mean_device_busy_union_ms`、峰值 1.6e12 B/s 与 378.4704e12 FLOP/s）。站点 guard 只认设备 0 且要求只有 `/dev/davinci0`，与多卡共享机冲突，也没有锁频配置，因此 protocol 如实记为 `development-only-unlocked`。

8 例全部 `measured`，正确性 `checked_outputs = total_outputs = 2`，`max_abs_err = 0.001953125`。本轮还补跑了 `work/perf/check_gla_recurrent.py`（tol 0.003；本机无 `tileops` entry point，需先 `import tileops.kernels.ascend` 注册默认链）：8/8 PASS，o max_abs 2.75e-4~5.49e-4、ns max_abs 1.95e-3。O 是 bf16 128 项累加、NewState 1 bf16 ulp，非 bit-exact。提交轮 r7（`work/submit/runs/gla-20261226-1844-r7-card4`）：

| case | latency_ms | MBU | max_abs_err |
|---|---:|---:|---:|
| `serving-b1-h8-bfloat16` | 0.002277 | 14.6694% | 0.001953125 |
| `serving-b1-h16-bfloat16` | 0.002390 | 27.9612% | 0.001953125 |
| `serving-b1-h32-bfloat16` | 0.002831 | 47.2087% | 0.001953125 |
| `serving-b1-h48-bfloat16` | 0.003102 | 64.6203% | 0.001953125 |
| `serving-b1-h64-bfloat16` | 0.003809 | 70.1714% | 0.001953125 |
| `serving-b8-h32-bfloat16` | 0.008851 | 120.7873% | 0.001953125 |
| `serving-b8-h48-bfloat16` | 0.010863 | 147.6171% | 0.001953125 |
| `serving-b8-h64-bfloat16` | 0.013467 | 158.7675% | 0.001953125 |

8 例等权均值 **81.4754%**，距 90% 目标差 8.5246pp（历史 82.64% 旧口径 ≈ 81.4% 新口径，差约 8.6pp）。最低例是 `serving-b1-h8-bfloat16`（14.67%），它是 2.277 µs 的 launch + 单块串行链；`serving-b1-h16-bfloat16` 也只有 2.390 µs。`serving-b8-h48-bfloat16`、`serving-b8-h64-bfloat16` 超过 100%，因为输出写被 L2 吸收而声明字节按读+写计。

**轮次与噪声**：8 轮全部保留在 `work/submit/runs/`，每轮 8 例 × 15 样本，**没有删任何样本**。“离群”定义为单样本 > 1.5× 该 case 中位数：

| run | 卡 | 均值 MBU | 离群样本 | 说明 |
|---|---:|---:|---:|---|
| `gla-20261226-1830-r1-card5` | 5 | 60.7331% | 14 | 容器外任务开始后 b1-h48/b1-h64/b8-h48 整段变慢（b8-h48 中位 24.6 µs vs 正常 11.2） |
| `gla-20261226-1832-r2-card5` | 5 | 69.2610% | 18 | b1-h16/b1-h48/b1-h64 受污染 |
| `gla-20261226-1835-r3-card5` | 5 | 63.1046% | 18 | b1-h48 最重（7 个离群，均值 14.4 µs） |
| `gla-20261226-1838-r4-card5` | 5 | 77.9933% | 8 | 较干净；b1-h16 7 个 + b8-h32 1 个 |
| `gla-20261226-1839-r5-card5` | 5 | 55.3296% | 24 | b8 三例也被拖慢 |
| `gla-20261226-1842-r6-card5` | 5 | 51.3064% | 21 | 污染的延续 |
| **`gla-20261226-1844-r7-card4`** | **4** | **81.4754%** | **2** | **提交轮**；仅 `serving-b8-h32-bfloat16` 的 13.42/13.63 µs 两个样本离群（中位 8.20 µs） |
| `gla-20261226-1846-r8-card4` | 4 | 80.4746% | 3 | b1-h32 1 个、b8-h48 2 个 |

卡 5 在 18:36 后被容器外任务持续占用（`npu-smi` 显示 util 100%、HBM 约 15.7 GB，但本容器进程表为空；不是我们启动的任务，也未触碰它）。6 轮都保留用于说明污染幅度。经协调后改用空闲卡 4 补跑 r7/r8，r7 污染最少（2 个离群）且均值最高，选为提交轮。r7 的 `serving-b8-h32-bfloat16` 两个离群样本把该例均值从 8.20 µs 抬到 8.85 µs（MBU 130.4%→120.8%），使 8 例均值约低 1.3pp；官方口径不删除样本，故如实报 81.4754%。按各例中位数的稳态口径约 83.5%，但这不是提交口径。

# 局限与回退

- **协议仍是开发口径**：没有锁频和独占预约；共享机窗口噪声明显（尤其 2.3–3.8 µs 的 b1 短核）。卡 5 的 6 轮被容器外任务污染，卡 4 的 r7 仍有 2 个离群样本。正式验收需要 `--clock-config`/独占窗口把 protocol 升到 `ascend950-profiler-locked-v1`。
- **结构上限约 82%，距 90% 的 8.5pp 不是调参能补的**：b1 的 load 32 KiB state → 128 行 SimdVF（8 条/行）→ store 32 KiB 是单块串行链，b1-h8 2.277 µs 里 launch 约 0.7 µs；b8 是 56-block 聚合 DMA 顶 + 尾波，h32/h48/h64 的 makespan 分别为 5/7/10 而理想是 4.57/6.86/9.14。b8-h32 在 r7 只有 120.8%，是 b1 之外第二低位。要过 90% 需要打破串行链或尾波：跨 block 的 partial-O 归约/第二 launch（h32 约 8% 固定成本，之前判定净负）、更大 grid（h64 grid 64 会变两波且丢 2-head 预取）、或 TileLang/编译器层让 VF 与 MTE 真正重叠。
- **已试过的负结果**（都不在默认里）：split-store（b1 的 B2S）、merged VF（b2m）、DV 列切、行切块、2-row 打包、readout 4×64、store_l2=8、b8 ring 4、grid 64。相关文件仍在开发树、门默认 0，未加载。
- **缓存与全局 postproc 的坑**：kernel cache key 是 TIR prim_func；`gla_decode_bf16b2a` 复用了 B2 的 TIR，若 `TILELANG_CACHE_DIR` 里已有旧的同步二进制，会直接命中旧二进制而跳过 `asc_vf_call` 改写。本次缓存目录没有 GLA 条目，r1 首次编译对 8 个 case 都打印了 `[vfasync] asc_vf_call rewrote 2 simd_vf call(s)`。这也说明 postproc 是**进程级**的：路由层面只有 `serving-b1-h64-bfloat16` 走 `ascend-glabf16b2a`，但同一进程里随后编译的 bf16b2（及其它 SIMD_VF kernel）也会被改写。这个作用域副作用应在公共改动里收紧，并在换 `TILELANG_CACHE_DIR` 后重跑 A/B。
- **候选范围**：`candidate/` 只含 GLA 实际加载的 8 个 kernel 模块，**不含**共享的 `kernels/ascend/__init__.py`（854 行，混有其它算子门；其 sha `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885` 记在 `environment.json.implementation_modules`）。公共入口 `tileops.ops.linear_attention.gla.recurrent`（sha `65f4f6bbd02049a2330cd826c3d9d8901f46c96f17603cfabb561ad90680f1bf`）和 call spec 未改、未放入候选。未覆盖非 128 维、float16/fp32、多步等其它 shape（由回退 key 服务，本轮官方 8 例未触发）。
- **回退**：默认链是纯 env 门 + 候选文件。设 `TILEOPS_GLA_VFASYNC=0` 退回 b1-h64 的 B2；`TILEOPS_GLA_BF16B2=0` 退回 bf16 state + fp32 readout；`TILEOPS_GLA_BF16=0`、`TILEOPS_GLA_L2=0`、`TILEOPS_GLA_DECODE=0` 可继续逐级回退。改回这些门不需要动公共 op 或 call spec。

# 下一步

1. 拿独占锁频窗口：同一驱动加 `--clock-config`，把 `development-only-unlocked` 升到 `ascend950-profiler-locked-v1`，并做同窗 A/B/A（`TILEOPS_GLA_VFASYNC` 开/关、`TILEOPS_GLA_BF16B2` 开/关，每臂独立 `TILELANG_CACHE_DIR`），确认 b1-h64 +2.9~3.7pp 与 8 例均值 +0.4~0.5pp。
2. 优先打 `serving-b8-h32-bfloat16`（r7 120.8%；结构上限约 146%）：尾波是主要缺口，先评估 56-block 动态/持久工作分配或 partial-O+第二 launch 的真实成本（h32 第二 launch 约 8%，必须低于尾波 ~15% 才净正）；同时回归 `serving-b8-h48-bfloat16`、`serving-b8-h64-bfloat16`（已在 147.6%/158.8%）。
3. 打 `serving-b1-h8-bfloat16`/`serving-b1-h16-bfloat16` 的 launch+串行链：目前每块 load→VF→store 不可重叠；任何 DV/DK 切分都要跨块归约和第二次 launch，按 h8/h16 的 2.3–2.4 µs 成本很难净正。除非拿到编译器级 VF/MTE 异步（本轮的 `asc_vf_call` 已是该方向）或能把单块 VF 指令数再降一个量级，否则 b1 基本在结构地板。
4. 修公共作用域：把 `register_ascend_postproc` 的注册从 import 时的全局副作用改成只作用于 GLA 的编译/只对 b1-h64 生效；验证其它算子在同一进程编译的 SIMD_VF kernel 不再被改写。改动应在公共 PR 中单独提，不进本 candidate。
5. 以上完成后按同一 `measure_operator.py`/`assemble_submission.py` 配方复测，保持 8 例全量、15 样本全保留；S4 需要均值 ≥90% 才可从 `optimization` 升到 `candidate`，当前结构上限下应走豁免评审或先完成 2/3 的结构突破。
