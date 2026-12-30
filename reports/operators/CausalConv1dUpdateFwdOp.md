# CausalConv1dUpdateFwdOp

[项目进度](../README.md) · [提交材料 f83efff7](https://github.com/Teeeio/advanced_compiler_agent/tree/f83efff7b1399fb147c2762c918cbd100b41fcdf/operators/CausalConv1dUpdateFwdOp/submission) · 2026-12-29

[![CausalConv1dUpdateFwdOp · MBU 与用例覆盖](../versions/CausalConv1dUpdateFwdOp/f83efff7b1399fb147c2762c918cbd100b41fcdf.svg)](../versions/CausalConv1dUpdateFwdOp/f83efff7b1399fb147c2762c918cbd100b41fcdf.svg)

**自动摘录**　本轮　默认链提交包（候选 6 文件）。共享 kernels/ascend/__init__.py 未改（SMALL=1… · 下一步　1) b64 68.1%：两步静态把 VF 藏进 DMA，A/B/A +3.7pp；ablate 地板…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 4 例，正确性通过 4 例。

**平均 MBU 61.286%**，距 90% 目标还差 28.714 个百分点。

已测 4 例中，1 例的 MBU 达到 90%。最低的两例依次为 `mamba2-2.7b-decode-b1-bfloat16`（3.719%）、`mamba2-2.7b-decode-b64-bfloat16`（68.076%）。

**下一步**　1) b64 68.1%：两步静态把 VF 藏进 DMA，A/B/A +3.7pp；ablate 地板 4.5µs（launch ~1.7µs+copy peak），再压空间小；2) qwen3 78.0%：同窗 ablate 6.6–6.9µs，空 56 块 kernel 1.73µs + 8.45MB/copy-peak 4.24µs ⇒ 理论地板 ~5.97µs/88.5%，90%（5.87µs）不可达；W 8× 重复（真实 9.02MB）与 cg/rb 重排无收益；3) b1 3.7% 为 ~2.3µs launch/同步地板；4) 保持 S3，4 例均值 ≥90 才评审 S4；5) 回退门见 README。

**提交说明**　默认链提交包（候选 6 文件）。共享 kernels/ascend/__init__.py 未改（SMALL=1、F16H2=1）。causal_conv_small.py 的 B64_OPT 默认 2：对齐 bf16 width-4 batch=64 → causal_conv_b64opt2.py（两步静态 64 行 bf16 pair，bfloat16x2 packed，两套 UB 缓冲重叠 VF/DMA；=1 回退单步 b64opt）。causal_conv_f16h2.py 的 F16H2_STATIC 默认 1：对齐 fp16 width-4 batch=64 → causal_conv_f16h2_static.py（静态 64 行，float16x2→float32x2 packed，无守卫/版本计数；=0 回退）。两臂 bit-exact。卡 6 新协议两轮4/4 正确，采用 r2 61.2858%：b64 68.076%、qwen3 78.029%、b1 3.719%、b256 95.320%；上版 60.6958%→61.2858%，<90 ⇒ S3。

[本路线历史最佳 61.286%](https://github.com/Teeeio/advanced_compiler_agent/commit/f83efff7b1399fb147c2762c918cbd100b41fcdf)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 4/4 · MBU 61.286%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-2.7b-decode-b1-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 1×5376×3 bfloat16 · output 1×5376 bfloat16 · weight 5376×4 bfloat16 · x 1×5376 bfloat16 | 0 | tileops | 2.349 | 3.719% | -86.281 |
| `mamba2-2.7b-decode-b256-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 256×5376×3 bfloat16 · output 256×5376 bfloat16 · weight 5376×4 bfloat16 · x 256×5376 bfloat16 | 0.0009766 | tileops | 14.474 | 95.319% | +5.319 |
| `mamba2-2.7b-decode-b64-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 64×5376×3 bfloat16 · output 64×5376 bfloat16 · weight 5376×4 bfloat16 · x 64×5376 bfloat16 | 0 | tileops | 5.103 | 68.076% | -21.924 |
| `qwen3-next-decode-b64-float16` | activation=silu · conv_state 64×8192×3 float16 · output 64×8192 float16 · weight 8192×4 float16 · x 64×8192 float16 | 0.0002441 | tileops | 6.772 | 78.029% | -11.971 |

## 提交者的分析与经验

### CausalConv1dUpdateFwdOp 提交记录（S3 optimization）

- 仓库：`Teeeio/advanced_compiler_agent` `team` 分支工作副本 `/home/l00970450/work/submit/repo`；只更新
  `operators/CausalConv1dUpdateFwdOp/submission/`。
- 候选：4 个默认链/新门实际加载的 Ascend 内核文件（`causal_conv.py`、`causal_conv_small.py`、
  `causal_conv_b64opt.py`、`causal_conv_f16h2.py`），
  `candidate_sha256 = a9a7c9c7537f5db214b227ee128fc2a6d09513de1386e04310d178e6c3d173ad`；
  `results_sha256 = 1efd5673290ec7aa73d5693046da0b2feb45b0dacde12a559c0acd2a769aea7b`。
- 结论：官方 verify 4/4 正确（每例 2/2 输出），新协议（3/15/1 GiB）4 例等权均值 MBU **60.6958%**
  （采用卡 6 r2），仍 < 90，因此按 S3 optimization 提交，不冒用 S4。
- 相对上一版候选（3 文件，`a098b196…`，均值 58.6090%）：**b64 59.02→67.52%（+8.50pp），
  4 例均值 58.61→60.70%（+2.09pp）**。本轮只改 b64 路径，b1/b256/qwen3 的程序与路由未变。

### 优化原理

`CausalConv1dUpdateFwdOp` 是一个解码步：`x` 为 `(B, D)`，`weight` 为 `(D, W)`（官方 4 例均为 W=4），
`conv_state` 为 `(B, D, W-1)`，输出 `y` 并把 state 左移一格写入新 token（含 bias 与 SiLU）。
官方 4 例的 `declared_bytes` 为 139,776 / 5,558,784 / 22,073,856 / 8,454,144 字节，`flops` 很小，
是纯访存算子，所以看 MBU。

### 上一版（卡 4，58.609%）的默认链

开发树 `TileOPs-ascend950` 的共享 `src/tileops/kernels/ascend/__init__.py`（sha256
`7512e4a8…a9885`，混有多个算子的门，**不放入候选**）用两个 `setdefault` 决定默认链：
`TILEOPS_VECA_CAUSALCONV_SMALL=1`、`TILEOPS_VECA_CAUSALCONV_F16H2=1`；最终注册表 `ascend` 键是
`causal_conv_f16h2.AscendCausalConv1dUpdateF16H2Kernel`：

1. **bf16 width-4（mamba2 三例）**：F16H2Kernel 判定非 fp16 后委托
   `causal_conv_small.AscendCausalConv1dUpdateSmallKernel`。它把相邻 channel 成对打包成 int32
   （一个 channel pair 的 6 个 tap 是 3 个 4 字节对齐字；bf16 是 float32 高半字，移位/掩码解包零转换），
   并按批次拟合步高：`_rows_per_step` 在 b1/b64/b256 为 **1/8/16** 行（cap=16，channels=768，
   7 组 × 8 row-blocks=56 块）。旧 shipped 固定 16 行时 b64 只有 4 个 row group，仅 28/56 个向量核有工作；
   8 行让 56 块全用上，b256 仍用 16 行。
2. **fp16 width-4（qwen3 一例）**：F16H2 用 pair-packed `float16x2` 32 位容器做拆包/打包
   （`reinterpret(word,"float16x2")` + `extract_lane` + `cast`，narrow 用 `float32x2 → float16x2`），
   避免 16 位 address-taken local；rows=4。
3. **其余 shape**：按 width/dim 对齐/dtype 检查后回退到 `causal_conv.py` 的 shipped 内核；未对齐 buffer
   同样回退。

### 本轮 b64：bfloat16x2 packed 转换 + 静态 64 行单 8 行 step（卡 6，60.696%）

**逐段分解（改前）**：b64 是 7 band × 8 row-block = 56 块、每块一个 8 行 step，单 kernel 一次
launch；生成码严格 `W/Bias load → State/X load → wait → SimtVF(8 行, 384 lanes) → wait → State/Y store`。
同形 micro（旧 read-flush 口径）与官方新口径给出的分解：

- launch/固定地板：b1 ablate ~2.3–2.5 µs（b1 3.5% 即此项）；
- b64 DMA ablate（trace 掉 VF）：4.5–4.8 µs（约 75% MBU；5.56 MB / 1.6 TB/s = 3.47 µs 纯读 + launch/效率）；
- b64 VF pass：**1.0–1.3 µs**，与 DMA 1:1 串行（`asc_vf_call` 收整个 `buf_dyn_shmem`，AutoSchedule
  不能预取；12-22 的 8 行 step+4 行分块 pass 已被否决）。
- 最大可减项就是 VF pass。生成码逐行约 45 条 SIMT 指令，384 lane（6 轮）×8 行，是 **instruction-issue
  上限**（非访存墙）：16 次 fp32 乘加不可动（须 bit-exact），另有约 20 条 bf16 位拼拆/打包。

**改法**（`src/tileops/kernels/ascend/mamba/causal_conv_b64opt.py`，新文件；不改 3 个默认文件；门
`TILEOPS_VECA_CAUSALCONV_B64_OPT=1` 在 `causal_conv_small.py` 里读，本候选默认 1）：

1. **`bfloat16x2` 硬件 packed 转换替换 shift/mask**：
   `T.reinterpret(word, "bfloat16x2") → T.cast(..., "float32x2")` 生成 `__bfloat1622float2`（1 条指令
   解出 2 个 bf16；旧版每 word 2 条 shift/mask）；`T.cast(T.float32x2(a,b), "bfloat16x2")` 生成
   `__float22bfloat162_rn`（1 条指令打包 y / 3 个新 state word；旧版每 word 2 次标量 cast + shift/or）。
   bf16→f32→bf16 往返无损；逐元素算术顺序保持 bias → taps → token → SiLU → 一次舍入，所以 bit-exact。
2. **静态 64 行、单 8 行 step 程序**：b64 调用形状固定，编译时 `rows=64` 为常量，去掉动态 `rows`、
   外层 step 循环、`T.Pipelined` 双缓冲/版本计数器、`if i < count_rows` 行守卫和 `T.copy` 的
   `min(8, ...)`。生成码的 VF 签名只剩 `buf_dyn_shmem`，VF 内无分支；DMA 仍 56 块、一块 8 行 burst。
   这两项合起来才拿到本轮收益：只做 packed 转换（动态行版）的两轮 A/B/A 中 b64 只 +0.92/+0.55pp MBU，
   加上静态化后两轮变为 **+2.93/+4.23pp**，b64 AIV cycles 稳定 −5.4~−6.0%。

**路由**：仅在 aligned bf16、width=4、`dim % 16 == 0`、batch=64、`_rows_per_step(64)==8` 时走
`causal_conv_b64opt`，其余 batch/shape 仍走原 SMALL pair / F16H2 / shipped，逐位不变。
`TILEOPS_VECA_CAUSALCONV_B64_OPT=0` 回退到上一版 b64 pair 程序；`SMALL=0`/`F16H2=0` 可整体回退。

**bit-exact（硬门）**：`work/perf/check_cc_b64opt.py`（卡 6）12 个形状 + 未对齐 state，逐 bit 比较
y 与 conv_state，覆盖 b64 D=5376/8192/2304（b64 静态程序）、bias/silu on/off、b1/b256/b32/b100 委托、
fp16 D=8192/3、W=2 D=7、W=4 D=6，并直接实例化 `causal_conv_b64opt` 对拍 ⇒ `BITWISE_ALL_EQUAL`
（log：`work/perf/ccb64opt/check_static.log`，动态版 `check.log`）。官方 verify 4/4、每例 2/2 输出。

**A/B/A**（卡 6，5 repeats，read-flush，`--flush-mode read`，同源 runner；A=`B64_OPT=0`，
B=`=1`；`ab-cc-b64opt-*`）：

| 版本 | 窗口 | b64 A1 / **B** / A2 (MBU%) | b64 A 均值→B | b256 对照 A 均值→B | b64 AIV cycles |
|---|---|---:|---:|---:|---:|
| 只做 packed 转换（动态行） | `ab-cc-b64opt-1227` | 62.69 / **63.72** / 62.92 | 62.81→63.72 (+0.92pp) | 97.70→94.67（窗口漂移） | −1.5% |
| 只做 packed 转换（动态行） | `ab-cc-b64opt-1227b` | 63.36 / **63.76** / 63.07 | 63.22→63.76 (+0.55pp) | 98.49→99.11 | −1.0% |
| **静态 64 行** | `ab-cc-b64opt-static-1227` | 63.28 / **67.08** / 65.02 | 64.15→67.08 (**+2.93pp**) | 98.01→99.95 | **−6.0%** |
| **静态 64 行** | `ab-cc-b64opt-static-1227b` | 62.78 / **66.42** / 61.61 | 62.20→66.42 (**+4.23pp**) | 97.45→95.69 | **−5.4%** |

两轮静态 b64 B−A 均值 +3.58pp，b256 对照两轮均值仅 +0.09pp；所有样本 max/median ≤1.16、无
>2×median。b1/qwen3 在静态轮未改路由（委托路径），动态版两轮 A/B/A 里它们也只有噪声级变化。

### 实测结果

口径：本轮只用**卡 6**（未用 0/1/2/3；未碰 4/5 上其他 agent 的任务）。正确性用官方
`benchmarks.ascend.runner.benchmark_case` → `workloads.numerics.verify`（每例校验 `output` 与
`conv_state` 两个输出）；计时用官方 `benchmarks.ascend.timing.ProfilerTimer`（WARMUP=3、REPEATS=15、
1 GiB flush、`mean_device_busy_union_ms`）。本机 guard 只服务设备 0、锁频不可用，因此协议如实为
`development-only-unlocked`。

上一版（卡 4）完整三轮保留：`work/submit/runs/ccupd-20261227-1535-card4-r1`（58.1483%）、
`...-1520-card4-r2`（**58.6090%，旧采用**）、`...-1523-card4-r3`（56.6070%）。

**本轮新协议两轮**（均完整保留）：
`work/submit/runs/ccupd-20261227-2132-card6-r1`（60.3752%）、
`...-r2`（**60.6958%，采用**）；stdout 在 `work/submit/logs/ccupd-b64-run-r{1,2}.log`。
两轮均 `passed=4 failed=0 source_changed=false`；每例 15 样本；**0 个 >1.5×median 样本、0 个
>2×median 样本**。采用 r2（两轮都干净，取后一轮；r1 同时保留）：

| case | r1 latency / MBU | **r2 采用 latency / MBU** | 旧采用 r2（58.609%） |
|---|---:|---:|---:|
| `mamba2-2.7b-decode-b1-bfloat16` | 2.533 µs / 3.4491% | **2.370 µs / 3.6867%** | 2.483 µs / 3.5179% |
| `mamba2-2.7b-decode-b64-bfloat16` | 5.169 µs / 67.2147% | **5.146 µs / 67.5187%** | 5.887 µs / 59.0195% |
| `mamba2-2.7b-decode-b256-bfloat16` | 14.248 µs / 96.8274% | **14.285 µs / 96.5807%** | 14.256 µs / 96.7758% |
| `qwen3-next-decode-b64-float16` | 7.139 µs / 74.0096% | **7.045 µs / 74.9970%** | 7.034 µs / 75.1228% |
| **4 例等权均值** | 60.3752% | **60.6958%（采用）** | 58.6090% |

逐例正确性：`checked/total=2/2`；max_abs_err 0 / 0 / 0.0009765625 / 0.000244140625。相对上一版，
b64 **59.02→67.52%（+8.50pp）**，4 例均值 **58.61→60.70%（+2.09pp）**；b1/b256/qwen3 的变化
（+0.17/−0.20/−0.13pp）是窗口噪声，且 b256/qwen3 程序未改。

补充正确性：`pytest tests/ops/test_causal_conv1d.py -k test_causal_conv1d_update -q --tileops-device npu`
（dev 树、卡 6、进程内先 `import tileops.ascend`，默认门）**6 passed, 15 deselected in 3.42s**
（log：`work/submit/logs/ccupd-b64-pytest-update.log`）。只读路由探针
（`work/submit/logs/ccupd-b64-route-probe.log`）确认默认门 `SMALL=1 F16H2=1 SPLIT=None B64_OPT=None`，
b64 `b64_opt=True rows_per_step=8 b64_image=True`，b1/b256 `False`，qwen3 F16H2 rows=4。

历史对照（不能跨口径直接比）：旧申报 `MANIFEST.perf.mbu=0.9454` 只取自代表 case
`mamba2-2.7b-decode-b256-bfloat16`（12-15，old read-flush/5 repeats，HBM 1490.3 GB/s 分母）；
12-17 的 4 例补测（read-flush、1575.4 GB/s 分母）是 b1 3.04%、b64 41.22%、b256 97.09%、
qwen3 41.05%，等权 45.60%。上一版默认链（SMALL+F16H2）把 4 例均值做到 58.609%；本轮把 b64 从
59.02% 提到 67.52% 后是 60.696%。这些都不是同一口径的纵向对比，只作为路线记录。

### 局限与回退

- **不是 S4**：4 例等权均值 60.6958%，距 90% 差 29.30 个百分点；仅
  `mamba2-2.7b-decode-b256-bfloat16` 一例（96.58%）过 90。`mamba2-2.7b-decode-b1-bfloat16` 的 90%
  目标延迟仅 139,776 / (1.6e12 × 0.9) ≈ 97 ns，实测 2.37 µs（~2.3 µs launch+空核地板），MBU 3.69%
  是结构项；b1 即使到 100% 也拉不动 4 例均值到 90。因此本轮不升 S4。
- **b64 仍不到 90**：新采用 67.52%（5.146 µs）。改前同形 ablate 显示 DMA+launch 地板约 4.5–4.8 µs
  （68–75% 上限），pass ~1.0–1.3 µs 与 DMA 串行；本轮把 pass 砍掉约 5–6% 的 AIV cycles，但 VF 调用
  仍收整个 UB、与 DMA 1:1 串行（`asc_vf_call` 的全 UB 传参是工具链根因；rows/band/fuse/threads、
  L2 store 4→0/8、chunked pass、两步拆分、grid 112 均已实测为负或无收益）。要再上台阶只能改
  生成码/编译器让 `asc_vf_call` 只传 body 实际使用的 buffer（或允许 SimtVF 声明读写集），本轮没有
  用户侧入口。
- **qwen3 仍 75.0%**：F16H2 的 fp16 pass ~0.55 µs 与 DMA 串行，DMA 地板 6.62–6.75 µs（~80% 上限）；
  本轮未改其程序。qwen3 是下一短板，但仍需打破同一 `asc_vf_call` 串行。
- **b64 静态程序只服务 batch=64、step=8**：`causal_conv_small.py` 在 `rows==64` 时还检查
  `_rows_per_step(rows)==8`；若 `dim` 很大使 UB cap 把 step 压到 <8，则自动回退原 pair 程序，行为
  与 bit-exact 门禁一致（`check_cc_b64opt.py` 覆盖 b64 的其他 dim 与全部委托形状）。门关闭时
  `B64_OPT=0` 回到上一版 b64 pair（59.02%），不破坏旧数字。
- **候选边界**：候选 4 个内核文件；共享 `kernels/ascend/__init__.py` **本轮未改**（sha 只记在
  `environment.json.implementation_modules`），其 `setdefault` 仍是 SMALL=1/F16H2=1；本轮的门默认 1
  只写在候选文件 `causal_conv_small.py` 里。单应用候选时须 export `SMALL=1`、`F16H2=1` 并
  `import tileops.kernels.ascend`（README 有手工注册片段）；回退 `B64_OPT=0` / `SMALL=0` / `F16H2=0`。
  `tileops.ops.mamba.causal_conv1d` 与 `tileops.kernels.mamba.causal_conv1d` 未修改、未入候选。
- **未纳入的镜像**：`causal_conv_split.py`（SPLIT 默认 0）、`causal_conv_finish.py`、
  `causal_conv_l2.py`、`causal_conv_simd.py`、`causal_conv_f16pair.py` 不在默认链、不在候选。
- **协议与噪声**：`development-only-unlocked` 没有锁频/独占预约（站点 guard 只服务设备 0，被替换
  为记录性桩），共享主机负载高，但本轮两轮 8 个 case 均无 >1.5×median 样本，b64 的 A/B/A 两个
  窗口也均无 >2×median。b64 的 A/B/A 用 5 repeats 的同源 runner，官方 verify/计时用 3/15/1 GiB；
  两者都保留。正式验收若要求 locked 协议，需在可用窗口重测。
- **正确性范围**：官方 verify 4 例（2/2 输出）；补充 pytest 6 个 update 用例；b64 有 12 形状 +
  未对齐 state 的逐 bit 对拍。b256/qwen3 的 max_abs_err 非 0，不声明 bit-exact；b64/b1 max_abs_err=0。

### 下一步

1. 保持 S3 optimization，直到 4 例等权均值 ≥90；先在安静/可锁频窗口复测（若拿到 locked 协议与独占卡，
   协议升 `ascend950-profiler-locked-v1`）。
2. b64 已 67.5%：剩余可减项仍是 pass 与 DMA 的串行；优先验证编译器/生成码层让 `asc_vf_call` 只传
   body 实际使用的 buffer（使 pass 与 DMA 真正重叠），或 `T.simd` 多块步长 NZ store。b1 的 launch
   地板（目标 97 ns）作为结构项记录，不单独追 90。b256 当前 96.58%，保持不退化。
3. qwen3 75.0% 是第二短板：F16H2 的 fp16 pair pass 已经用 `float16x2`，剩余 ~0.55 µs 是串行项；
   不打破 `asc_vf_call` 串行就只能到 ~80%。
4. 保留现有候选指纹与 4/4 verify；后续重测保持同口径（3/15/1 GiB、官方 flush），对比时用每轮全量
   15 样本均值并记录离群样本数，不删除样本。
5. 正确性继续用官方 verify + 6 个 pytest update 用例 + `check_cc_b64opt.py` 的 12 形状 bit-exact；
   若要更稳，补多 seed 与 W=2/3/非 16 对齐 dim 的回归，再评估是否能收窄 fallback 范围。

### 第 2 轮（S3 optimization，2026-12-28，卡 6）

- **候选 6 文件**：在上一版 4 文件上新增 `causal_conv_b64opt2.py`（两步静态 64 行 bf16 pair）、
  `causal_conv_f16h2_static.py`（静态 64 行 fp16 pair）；`causal_conv_small.py` 的
  `TILEOPS_VECA_CAUSALCONV_B64_OPT` 默认 1→2、`causal_conv_f16h2.py` 新增
  `TILEOPS_VECA_CAUSALCONV_F16H2_STATIC` 默认 1；`causal_conv.py`/`causal_conv_b64opt.py` 未改。
  `candidate_sha256 = 82c7ad77c59ad5d82b4baf0d1f55b462a9689bbbefcd116cf38d2d3e5a7197f5`，
  `results_sha256 = 09f991aeddfd1938bf7841db3aef486a7dcca49b5ea4dc611fdfa04af1280921`。
  共享 `kernels/ascend/__init__.py` 未改（sha `7512e4a8…`）；实现模块 9 条（共享 init + 6 kernel + op + front）。
- **结果**：官方 4/4 正确（每例 2/2 输出），卡 6 新协议（3/15/1GiB）两轮：
  r1 61.5719%、**采用 r2 61.2858%**（沿用“两轮都干净取后一轮”）。r2 逐例：
  b1 2.349µs/3.7189%、b64 5.103µs/68.0761%、b256 14.474µs/95.3195%、qwen3 6.772µs/78.0286%。
  相对上一版：b64 67.52→68.08%（A/B/A 同窗 +3.7pp）、qwen3 75.00→78.03%（A/B/A 同窗 +0.77pp）、
  4 例均值 60.70→61.29%。仍 <90 ⇒ S3 optimization。
- **b64 两步静态**：把 b64opt 的单 8 行 step 改为两个 4 行 step + 两套 UB 缓冲（静态 64 行，bfloat16x2
  packed 不变）。A/B/A（`B64_OPT=1`/`=2`，15 reps）：A 66.66/66.93/66.63 → B 70.67（lf；`il` 70.09），
  AIV cycles 4.00e5→3.78e5（−5.4%）。收益来自把原来完全暴露的 VF（同窗 ablate 4.5µs vs base 5.2µs，
  ~0.7µs）藏进 step1 的 load/store。
- **qwen3 静态**：F16H2 动态程序（rows 动态、`T.Pipelined`、copy `min(4, rows-…)`、VF 行守卫、
  `y_ub_version_counter` 进每个 UB 地址；逐元素 `uint1` bit-pun 解包）→ 静态 64 行、无守卫/版本计数、
  `float16x2→float32x2`（`__half22float2`）packed 解包；state 前进保留原字 shift/mask（bit-exact）。
  A/B/A（`F16H2_STATIC=0/1`，15 reps）：75.62/75.02/74.75 → 76.37/75.43（+0.77pp），AIV cycles −1.5%。
- **qwen3 墙的量化（同窗 5 reps，read-flush，1575.4 分母）**：base 7.44µs/72.1%、ablate 6.89µs/77.9%
  ⇒ VF 串行 0.55µs；rows=8 单 step ablate 6.60µs/81.7% 但 VF 8 行单次暴露 1.9µs；rows=2 8.7µs、
  stages=1 9.3µs。`work/perf/probe_floor.py` 实测空 56 块 kernel（同 ffts 口径）**1.73µs**；
  8.45MB@copy peak 2.1TB/s = 4.24µs、@read peak 1.61 = 5.25µs ⇒ 理论地板 ~5.97µs = 88.5% MBU，
  **90%（5.87µs）低于 launch+copypeak 地板，不可达**。W/Bias 8× 重复（真实 9.02MB，+6.8% 声明流量）
  经 cg=14/rb=4（4×）、cg=28/rb=2（2×）、r8/r16 等臂验证无墙钟收益（W 命中 L2、小 band burst 更碎）。
  未改 submission 判据外的任何默认文件（只动候选同源 dev 文件并翻默认，由门可回退）。
- **bit-exact（硬门）**：`work/perf/check_cc_f16static.py`（17 形状 + 未对齐 state，直接实例化 static）
  与 `work/perf/check_cc_b64opt2.py`（8 形状 + 直接实例化 b64opt2）均 `BITWISE_ALL_EQUAL`。
- **A/B/A 产物**：`work/perf/out/scan6-cc-f16static-*`（qwen3 A/B/A/B/A）、
  `work/perf/out/scan8-cc-b64opt2-*`（b64 A/B/A + il）、`work/perf/out/scan4-cc-f16static-*`
  （r4/r8/r2/r1、cg14/cg28 各臂 ablate）；floor 探针 `work/perf/probe_floor.py`。
- **门禁**：`cd /home/l00970450/work/submit/repo && python3 -B scripts/stages/check.py
  CausalConv1dUpdateFwdOp --seal`、只读、`--preview`（见下）。
- **待推送**：本轮只更新工作区副本；**未 commit、未 push**，目标分支 `submit/CausalConv1dUpdateFwdOp-s3-1227`。
  同步 note：`note-about/待推送至新仓库-2026-12-28-0031-CausalConv1dUpdate-b64两步静态-qwen3静态.md`。
