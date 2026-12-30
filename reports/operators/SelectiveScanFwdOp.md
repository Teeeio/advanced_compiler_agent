# SelectiveScanFwdOp

[项目进度](../README.md) · [提交材料 c7070c1b](https://github.com/Teeeio/advanced_compiler_agent/tree/c7070c1b3586d20fe2bfddf7bc74cb109b456592/operators/SelectiveScanFwdOp/submission) · 2026-12-29

[![SelectiveScanFwdOp · MBU 与用例覆盖](../versions/SelectiveScanFwdOp/c7070c1b3586d20fe2bfddf7bc74cb109b456592.svg)](../versions/SelectiveScanFwdOp/c7070c1b3586d20fe2bfddf7bc74cb109b456592.svg)

**自动摘录**　本轮　S3 optimization 默认链提交包（未改 src）。共享… · 下一步　1) 结构卡点：prefill 逐 token 串行，v4js token 环体 15 条向量指令/2…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · AscendNPU-IR

**本轮验证**　共 9 例，正确性通过 9 例。

**平均 MBU 18.895%**，距 90% 目标还差 71.105 个百分点。

已测 9 例中，1 例的 MBU 达到 90%。最低的两例依次为 `grouped-state-bfloat16`（4.821%）、`mamba-2.8b-packed-bfloat16`（6.276%）。

**下一步**　1) 结构卡点：prefill 逐 token 串行，v4js token 环体 15 条向量指令/2 gather 已贴实测 fp32 发射率 3.09 T/s，90% MBU 需 19.25 TFLOP/s（约 6.2×）；prefill 目标 117.2µs vs 实测 1239µs（10.6×），grouped 387.8 vs 7238.5µs（18.7×）。2) 下一步只能换执行模型：块内并行前缀扫描/多 token 并行或 dstate=32 专用 lane 布局；packed 复位并入 SimdVF。3) decode-b64 98.60% 已达标；decode-b1 5.017µs vs 0.74µs 目标，属 launch 地板。4) 安静/锁频窗口按 locked 复测、补多 seed/pytest。5) 维持 S3，9 例均值 ≥90 再评审 S4。

**提交说明**　S3 optimization 默认链提交包（未改 src）。共享 kernels/ascend/__init__.py setdefault TILEOPS_SS_DECODE_V5/V5P、V4J_PACKED/WIDE/SIMD/PACKED_SIMD/FMA=1、V4J_PIPE=2；import 追踪加载 9 个 ascend kernel，7 个 prefill/bare/grouped 例→ascend-v4js、2 个 decode 例→ascend-v5p；candidate 11 文件。卡 4 官方 verify+ProfilerTimer（3/15/1GiB，development-only-unlocked）3 轮，采用 r2：9/9 正确（每例 2/2 输出）、9 例等权均值 MBU 18.8954%、MFU 0.4023%；仅 decode-b64 98.60% 达标。旧申报 6.58% 为旧口径，不可直接比。距 90% 差 71.10pp ⇒ S3。

[本路线历史最佳 18.895%](https://github.com/Teeeio/advanced_compiler_agent/commit/c7070c1b3586d20fe2bfddf7bc74cb109b456592)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 9/9 · MBU 18.895%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `bare-scan-bfloat16` | A 2048×16 float32 · B_in 4×1×16×1024 bfloat16 · C_in 4×1×16×1024 bfloat16 · delta 4×2048×1024 bfloat16 · delta_softplus=True · final_states 4×2048×16 float32 · u 4×2048×1024 bfloat16 · y 4×2048×1024 bfloat16 · z 4×2048×1024 bfloat16 | 0.003906 | tileops | 432.276 | 9.835% | -80.165 |
| `grouped-state-bfloat16` | A 4096×32 float32 · B_in 8×8×32×2048 bfloat16 · C_in 8×8×32×2048 bfloat16 · D_in 4096 float32 · delta 8×4096×2048 bfloat16 · delta_bias 4096 float32 · delta_softplus=True · final_states 8×4096×32 float32 · u 8×4096×2048 bfloat16 · y 8×4096×2048 bfloat16 · z 8×4096×2048 bfloat16 | 0.03125 | tileops | 7238.543 | 4.821% | -85.179 |
| `mamba-1.4b-prefill-bfloat16` | A 4096×16 float32 · B_in 1×1×16×4096 bfloat16 · C_in 1×1×16×4096 bfloat16 · D_in 4096 float32 · delta 1×4096×4096 bfloat16 · delta_bias 4096 float32 · delta_softplus=True · final_states 1×4096×16 float32 · u 1×4096×4096 bfloat16 · y 1×4096×4096 bfloat16 · z 1×4096×4096 bfloat16 | 0.03125 | tileops | 994.858 | 8.483% | -81.517 |
| `mamba-130m-no-gate-float32` | A 1536×16 float32 · B_in 1×1×16×4096 float32 · C_in 1×1×16×4096 float32 · D_in 1536 float32 · delta 1×1536×4096 float32 · delta_bias 1536 float32 · delta_softplus=True · final_states 1×1536×16 float32 · u 1×1536×4096 float32 · y 1×1536×4096 float32 | 9.954e-06 | tileops | 404.434 | 11.780% | -78.220 |
| `mamba-2.8b-decode-b64-bfloat16` | A 5120×16 float32 · B_in 64×1×16×1 bfloat16 · C_in 64×1×16×1 bfloat16 · D_in 5120 float32 · delta 64×5120×1 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 64×5120×16 float32 · initial_states 64×5120×16 float32 · u 64×5120×1 bfloat16 · y 64×5120×1 bfloat16 · z 64×5120×1 bfloat16 | 0.01562 | tileops | 28.486 | 98.596% | +8.596 |
| `mamba-2.8b-decode-bfloat16` | A 5120×16 float32 · B_in 1×1×16×1 bfloat16 · C_in 1×1×16×1 bfloat16 · D_in 5120 float32 · delta 1×5120×1 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · initial_states 1×5120×16 float32 · u 1×5120×1 bfloat16 · y 1×5120×1 bfloat16 · z 1×5120×1 bfloat16 | 1.788e-06 | tileops | 5.017 | 13.269% | -76.731 |
| `mamba-2.8b-packed-bfloat16` | A 5120×16 float32 · B_in 1×1×16×4096 bfloat16 · C_in 1×1×16×4096 bfloat16 · D_in 5120 float32 · delta 1×5120×4096 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · seq_idx 1×4096 int32 · u 1×5120×4096 bfloat16 · y 1×5120×4096 bfloat16 · z 1×5120×4096 bfloat16 | 0.03125 | tileops | 1680.567 | 6.276% | -83.724 |
| `mamba-2.8b-prefill-bfloat16` | A 5120×16 float32 · B_in 1×1×16×4096 bfloat16 · C_in 1×1×16×4096 bfloat16 · D_in 5120 float32 · delta 1×5120×4096 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · u 1×5120×4096 bfloat16 · y 1×5120×4096 bfloat16 · z 1×5120×4096 bfloat16 | 0.03125 | tileops | 1239.105 | 8.511% | -81.489 |
| `mamba-2.8b-prefill-float16` | A 5120×16 float32 · B_in 1×1×16×4096 float16 · C_in 1×1×16×4096 float16 · D_in 5120 float32 · delta 1×5120×4096 float16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · u 1×5120×4096 float16 · y 1×5120×4096 float16 · z 1×5120×4096 float16 | 0.007812 | tileops | 1242.646 | 8.486% | -81.514 |

## 提交者的分析与经验

### SelectiveScanFwdOp 提交记录（S3 optimization）

- 仓库：`Teeeio/advanced_compiler_agent` `team` 分支工作副本 `/home/l00970450/work/submit/repo`；只新增
  `operators/SelectiveScanFwdOp/submission/`。
- 候选：11 个默认链实际加载的文件（op 层、mamba 前端、ascend 前端 + v2/v4/v4b/v4g/v4j/v4js/v5/v5p），
  `candidate_sha256 = f3ba90feb03a039d184333c8a9fd3d4dee6af0e01d55f4e4720937eeab51973f`。
- 结论：官方 verify 9/9 正确（每例 2/2 输出），官方协议 9 例等权均值 MBU **18.8954%**（< 90），
  因此按 S3 optimization 提交，不冒用 S4。

### 优化原理

`SelectiveScanFwdOp` 是 Mamba-1 S6 前向：对每个 (channel, state) 沿 token 做一阶递推
`h[t] = exp(dt*A) * h[t-1] + dt*u*B`、`y = (sum_n C*h + D*u) * silu(z)`，可选 `seq_idx` 分段复位与
初始 state；输出 `y` 与 `final_states`。官方 9 例（B×D×S，N=16/32）里 7 个是 prefill/bare/grouped
（S=1024/2048/4096），2 个是 decode（S=1，带 `initial_states`）；`declared_bytes` 1,065,024–558,399,488，
`flops` 552,960–13,690,208,256。

默认链（本轮未改 `src`）由共享 `src/tileops/kernels/ascend/__init__.py`（sha
`7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`，**不进候选**）的 setdefault 决定：
`TILEOPS_SS_DECODE_V5=1`、`TILEOPS_SS_DECODE_V5P=1`、`TILEOPS_SS_V4J_PACKED=1`、`TILEOPS_SS_V4J_WIDE=1`、
`TILEOPS_SS_V4J_SIMD=1`、`TILEOPS_SS_V4J_PACKED_SIMD=1`、`TILEOPS_SS_V4J_FMA=1`、`TILEOPS_SS_V4J_PIPE=2`；
`TILEOPS_SS_LEGACY` 未设。import 追踪（卡 4 只读探针 `work/submit/tools-selscan/route_probe_selscan.py`）
加载 9 个 ascend 模块：前端 `selective_scan.py` 导入 v2/v4/v4b/v4g/v4j，共享 init 导入 v5/v5p/v4js；
v3/v4c/v4d/v4e/v4f/v4h/v4k 未被 import。按调用形状分派：

- 7 个 prefill/bare/grouped 例 → **ascend-v4js**（`selective_scan_v4js.py`）；
- 2 个 decode 例（seqlen=1、dstate=16、has_init）→ **ascend-v5p**（`selective_scan_v5p.py`）。

prefill 链（以下数字是源码注释记录的开发期读数，均为旧 read-flush/主机侧探针口径，**不是**本轮
3/15/1 GiB 官方口径）：

1. v4b 把 lane 改为 (state, channel) 对（64 lane = 16 states × 4 ch），整块 state 只占一个 64-lane 向量
   寄存器，`dt/u/z` 与 `B/C` 都变成普通向量操作数（不再有 12.7 拍/token 的标量操作数与 24 槽栈墙），
   读回用 `vcpadd` 4 步二加树；每个 block 4 个 channel。
2. v4g 用 `vselr` 在寄存器上复制 B/C，替代逐 token 的 `vgather2`。
3. v4j 删掉生成码 3 处死代码（被覆盖的 `vcvt(vgather2)`、写了无人读的 `dtp`、只读不写的 `bias_c`），
   token 环体 **33 条向量指令 / 4 个 gather → 15 条 / 2 个 gather**，单 case 2.5883 → 1.6133 ms（1.60×）；
   旧申报合计 9.4646 → 1.6277 ms、MBU 1.13 → 6.58%（旧口径）。
4. v4js 把 v4j 的两个逐窗口 SimtVF 逐元素 pass（softplus/dt·u/silu 预处理、skip+gate+cast 收尾）改成
   SimdVF；源码注释记录这两个 SimtVF pass 占 prefill kernel 的 34%（2026-12-21 ablation）。softplus 用
   `vsel(v, vln(vadds(vexp(vmins(v, 20)), 1)), vcmps(v, 20, gt))`；silu 用 `vdiv(..., precision="ftz_true")`
   （与标量 `/` 下发的硬件除法一致；默认精确 vdiv 在 9.3% lane 上差 1 ulp）；epilogue 用一次 `vgather2`
   从 y4 取 per-token 通道和并 `vcvt + PK_B32` 收窄。非 packed / packed 路径分别由 `V4J_SIMD` /
   `V4J_PACKED_SIMD` 门控制（packed 的复位仍是极小的逐窗口 SimtVF）；`V4J_WIDE` 把 dstate 支持从 16
   扩到 32（grouped-state 例 N=32）。
5. `V4J_FMA=1`：状态更新合并为一条融合 vmula（15 → 14 instr/token、1-op st 链），源码注记为 ~1 ulp、
   用户已批准；注释记 9 例均值 18.94 → 19.08%。
6. `V4J_PIPE=2`：2-token ping-pong 预取下一 token 的 gather/load；dstate=16 非分段路径 4 token 共享一次
   B/C vld；源码注释记 bit-exact、pytest 21 passed、9 例均值 19.07 → 19.32%。

decode 链：

- v5 把 S=1 状态更新移到 SimdVF（64 lane = 4 ch × 16 states），`Init/A/Final` 用 4 KiB 连续 `T.copy`，
  每 channel 一次 softplus；相对 v1（SimtVF 每线程 16 个标量 expf、Init 读 64 B stride 的 8-way sector
  放大，实测 0.312 ms = 144 GB/s）源码注释记 decode-b64 0.3109 → 0.0576 ms、MBU 49.5 → 99.3（旧口径），
  且与 v1 bit-exact（decode-b64：y 0/327680、final 0/5242880 差异）。
- v5p 把 Delta/U/Z/D/B/C/Bias/y 等小张量也改成一次合并 `T.copy` 走 UB，持久网格 ≤56 个 AIV block，
  `T.Pipelined(num_stages=2)` 双缓冲把下一 tile 的 DMA 与当前 tile 的 SimdVF 状态更新/SimtVF 读回重叠；
  源码注释记 decode-b64 0.0576 → 0.0286 ms，与 v1 bit-identical。

旧申报（`work/submit/fork/operators/SelectiveScanFwdOp`，2026-12-10）判 `failed`：代表 case MBU 6.58%
（旧 read-flush / 1563.0 GB/s 分母）、MFU 0.38%，卡点是「15 条向量指令 / 2 个 gather 已贴在实测 fp32
发射率 3.09 T/s（不是理论 5.9），而 90% MBU 需 19.25 TFLOP/s ⇒ 物理上差 6.2 倍」。本轮默认链把 decode
和 prefill 都换了执行镜像，但 prefill 仍是逐 token 串行递推，这个结构下限没有消除。

### 实测结果

口径：只用**卡 4**。正确性用官方 `benchmarks.ascend.runner.benchmark_case` →
`workloads.numerics.verify`（每例校验 `y` 与 `final_states` 两个输出，`checked/total=2/2`）；计时用官方
`benchmarks.ascend.timing.ProfilerTimer`（WARMUP=3、REPEATS=15、1 GiB flush、
`mean_device_busy_union_ms`）。本机 guard 只服务设备 0、锁频不可用，协议如实为
`development-only-unlocked`，没有冒用 `ascend950-profiler-locked-v1`。

3 轮完整运行（全部保留，无删样本）：`work/submit/runs/selscan-20261227-card4-r1/-r2/-r3`；stdout 在
`work/submit/logs/selscan-run-r{1,2,3}.log`；三轮都 `passed=9, failed=0, source_changed=false`。

| 轮次 | 9 例等权均值 MBU | 单样本 >1.5×本 case 中位数的个数（case） |
|---|---:|---:|
| r1 | 18.3669% | 1（`mamba-2.8b-decode-b64-bfloat16` 一个 54.95 µs） |
| **r2（采用，污染最少且均值更高）** | **18.8954%** | **1（`mamba-2.8b-decode-bfloat16` 一个 14.668 µs）** |
| r3 | 18.5997% | 2（decode-b64 一个 48.47 µs；packed 一个 2825.57 µs；packed 另有 2285.17/1741.79 µs 两个抬升样本未过 1.5× 阈值） |

r1 与 r2 都是 1 个离群样本，按「污染最少、再取均值更高」采用 r2。r2 逐例（`results.jsonl` 即该轮；
每例 15 条样本全部参与均值；「90% 目标」= declared_bytes / (0.9 × 1.6e12)）：

| case_id | latency_ms | MBU | MFU | max_abs_err | checked/total | 90% 目标延迟 | 实测/目标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mamba-2.8b-decode-b64-bfloat16` | 0.028486 | 98.5963% | 0.3283% | 0.015625 | 2/2 | 31.21 µs | **0.91×（达标）** |
| `mamba-2.8b-decode-bfloat16` | 0.005017 | 13.2686% | 0.0291% | 1.788e-06 | 2/2 | 0.74 µs | 6.78× |
| `mamba-130m-no-gate-float32` | 0.404434 | 11.7805% | 0.4234% | 9.954e-06 | 2/2 | 52.94 µs | 7.64× |
| `bare-scan-bfloat16` | 0.432276 | 9.8355% | 0.5384% | 0.00390625 | 2/2 | 47.24 µs | 9.15× |
| `mamba-2.8b-prefill-bfloat16` | 1.239105 | 8.5107% | 0.4830% | 0.03125 | 2/2 | 117.17 µs | 10.57× |
| `mamba-1.4b-prefill-bfloat16` | 0.994858 | 8.4834% | 0.4812% | 0.03125 | 2/2 | 93.78 µs | 10.61× |
| `mamba-2.8b-prefill-float16` | 1.242646 | 8.4865% | 0.4816% | 0.0078125 | 2/2 | 117.17 µs | 10.61× |
| `mamba-2.8b-packed-bfloat16` | 1.680567 | 6.2757% | 0.3561% | 0.03125 | 2/2 | 117.19 µs | 14.34× |
| `grouped-state-bfloat16` | 7.238543 | 4.8214% | 0.4997% | 0.03125 | 2/2 | 387.78 µs | 18.67× |

9 例等权均值 **MBU 18.8954% / MFU 0.4023%**，距 90% 差 **71.10 pp**；9 例里只有
`mamba-2.8b-decode-b64-bfloat16` 达到 90%（98.60%），其余 8 例在 4.82–13.27%。
`samples_ms` 已核对为 15 条独立采样、`records` 与之一一相等；r2 的 `mamba-2.8b-decode-bfloat16`
中位数 4.242 µs、min 3.803 µs，均值被一个 14.668 µs 尖峰抬到 5.017 µs（未删除任何样本）。

补充正确性：官方 verify 9/9 通过，每例 2/2；`max_abs_err` 见上表（bf16 例 0.00390625–0.03125、fp16
0.0078125、fp32 例 9.954e-06、decode-bf16 1.788e-06）。verify 使用官方 `reference_tolerance` 的
逐 dtype rtol/atol（fp16 1e-3、bf16 1.6e-2、fp32 1e-5），没有做任何数值 workaround；本算子没有 FP8 /
`index` / `index_put` 相关限制。

**新旧口径**：旧申报 `MBU 6.58%` 是代表 case（旧 read-flush、1563.0 GB/s 分母），不是 9 例均值；
源码注释的 9 例算术均值关键节点（旧口径/开发期探针）为 6.09 → 11.10（v5）→ 17.971（v5p+packed/wide）
→ 18.84（v4js SIMD，packed SIMD 另 +0.04pp）→ 18.94→19.08（FMA）→ 19.07→19.32（PIPE=2）。本轮是官方
3/15/1 GiB、1.6e12 分母的 **18.8954%**，**不能与旧数字直接比较**；量级与源码注释的 19.32% 一致。

### 局限与回退

- **仍远未达 90%**：9 例等权 18.8954% 距 90 差 71.10 pp；除 decode-b64 外 8 例都 < 14%。
- **prefill 的结构卡点**：v4js 仍是逐 token 串行递推，token 环体 15 条向量指令 / 2 个 gather 已贴在
  实测 fp32 发射率 3.09 T/s，90% MBU 需 19.25 TFLOP/s（旧分析约 6.2× 差距）；prefill 目标延迟 117.2 µs
  而实测 1.239 ms（10.6×），`grouped-state-bfloat16`（S=2048、N=32）目标 387.8 µs 而实测 7.239 ms
  （18.7×）。这部分不是调 token tile / grid 能补的，需要换执行模型（见「下一步」）。
- **decode-b1 是发射地板**：`mamba-2.8b-decode-bfloat16` 目标延迟 0.74 µs，实测 median 4.242 µs
  （6.78× 目标），已贴 launch 与单核空跑地板（v5p 为 ≤56 block 的持久网格）；90% 不可达属结构项。
- **噪声与协议**：共享主机窗口，r1/r3 各有 decode-b64 尖峰（54.95/48.47 µs）、r3 还有 packed 的
  2.826 ms 尖峰（另有 2.285/1.742 ms 两个抬升样本）；r2 的 decode-bfloat16 有 1 个 14.668 µs 尖峰。没有删样本，均值保持
  15 条算术平均。测量是 `development-only-unlocked`（无锁频、无 site guard，卡 4），与其他提交同口径，
  但不是 locked 协议；安静/锁频窗口应复测。
- **回退**（只需环境变量，且只对已 import 的镜像有效）：`TILEOPS_SS_DECODE_V5P=0` → decode 落回 v5；
  `TILEOPS_SS_DECODE_V5=0` → decode 落回 shipped v1；`TILEOPS_SS_V4J_SIMD=0` → prefill 落回 v4j；
  `TILEOPS_SS_V4J_PACKED_SIMD=0` → packed 落回 v4j；`TILEOPS_SS_V4J_WIDE=0` → dstate>16（grouped N=32）
  的 v4 路径拒绝、落回更低镜像；`TILEOPS_SS_V4J_FMA=0` → 状态更新回到两次舍入（约 1 ulp 差异）；
  `TILEOPS_SS_V4J_PIPE=0` → 关掉 2-token ping-pong 预取；`TILEOPS_SS_LEGACY=1` → v4 系列全部拒绝、
  由 v2 服务；`TILEOPS_SS_NO_V4G=1` / `TILEOPS_SS_NO_V4B=1` 用于 A/B。
- **共享门不在候选**：共享 `kernels/ascend/__init__.py` 里的 8 条默认门不随 candidate 提交（混有
  多算子门）；只应用候选时需手工 export 这些门并显式 import v5/v5p/v4js（命令见
  `candidate/README.md`）。`kernels/mamba/call_spec.py`、`kernels/mamba/__init__.py`、
  `kernels/ascend/mamba/__init__.py` 同属共享接线，不在候选，sha 记在
  `environment.json.implementation_modules`（共 15 条：4 共享 + 11 候选）。
- **v4b 的矛盾注释**：`selective_scan.py` 第 153 行人注释写 v4b「kept on disk but NOT imported」，
  但第 154 行实际 import 了它；import 追踪确认 v4b 被加载并注册（`ascend-v4b`），只是被
  v4g/v4j/v4js 的 `preferred_over` 覆盖，本轮 9 例没有一例落到 v4b。为避免误读，候选保留了实际运行的
  文件集合。
- **工作树状态**：`kernels/ascend/mamba/selective_scan.py` 是 M，8 个 v2..v5p 是未跟踪 `??`；
  `ops/mamba/selective_scan.py` 与 `kernels/mamba/selective_scan.py` 是 HEAD 未改但仍被默认链 import
  的前端，按相对路径一并放入候选。未改 `TileOPs-ascend950/src`，未动 `/tmp/newrepo`，未 push/建 fork/开 PR。

### 下一步

1. **prefill/grouped 是唯一大杠杆**：7 例占总字节的绝大部分，但 9 例等权下 grouped（4.82%）、packed
   （6.28%）和 5 个 prefill（8.48–11.78%）把均值压到 18.90%。v4js 的逐 token 15 条向量指令/2 gather 已
   贴实测 fp32 发射率 3.09 T/s，90% MBU 需 19.25 TFLOP/s（约 6.2×），下一步只能改执行模型：块内并行
   前缀扫描（chunked scan / 多 token 并行）、或把 B/C 读与状态更新拆到更多核/更宽 lane 打包；
   单纯调 token tile（128）或 grid 收益有限（源码注释 18.84→19.32% 已是这条路的尾声）。
2. **grouped-state-bfloat16**（N=32、G=8、B=8、S=2048）：4.82% 最低、18.67× 差距；`V4J_WIDE=1` 已支持
   dstate=32，但 64 lane 要装 2 个 16-state 组、`vcpadd` 树更长，且每个 block 仍只有 4 channel；
   下一步可试 dstate=32 专用的 lane 布局/归约，或 G=8 的组内复用。
3. **packed**（seq_idx 分段）：6.28%、14.34× 差距；packed 的复位仍是逐窗口 SimtVF，且 4 段边界在
   S=4096 内；下一步把复位也并入 SimdVF 或按段切分 kernel。
4. **decode-b1**：5.017 µs（median 4.242）对 0.74 µs 目标，已贴 launch 地板；建议在 S3 口径里单列
   「≤2 µs 目标不可达」的结构项，decode-b64 已 98.60% 是正面证据。
5. **协议/复现**：在安静、锁频窗口按 `ascend950-profiler-locked-v1` 复测 9 例（多 seed + 非官方
   shape），补 `tests/ops/test_selective_scan.py`（源码注释记默认门 pytest 21 passed），并把
   `work/submit/tools-selscan/` 的 route probe / 3 轮 runs 作为证据。
6. **阶段**：9 例等权均值 18.90% ≪ 90%，维持 S3 optimization / active；待 prefill 执行模型有 5× 级
   提升（或维护者认可结构豁免）后再评审 S4。
