# NSAVarlenFwdOp

[项目进度](../README.md) · [提交材料 ee516a18](https://github.com/Teeeio/advanced_compiler_agent/tree/ee516a18a67618cfcd5c93a65e43f790d542dacb/operators/NSAVarlenFwdOp/submission) · 2026-12-31

[![NSAVarlenFwdOp · MBU 与用例覆盖](../versions/NSAVarlenFwdOp/ee516a18a67618cfcd5c93a65e43f790d542dacb.svg)](../versions/NSAVarlenFwdOp/ee516a18a67618cfcd5c93a65e43f790d542dacb.svg)

**自动摘录**　本轮　OpenTileIR 路线（candidate 3 文件，Triton-Ascend 3.6.0 +… · 下一步　1) 让上游修“标量块号+affine tile”codegen（循环外/static 会 AICORE…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · OpenTileIR

**本轮验证**　共 4 例，正确性通过 4 例。

**平均 MBU 5.319%**，距 50% 目标还差 44.681 个百分点。

已测 4 例中，0 例的 MBU 达到 50%。最低的两例依次为 `prefill-ragged-bfloat16`（3.999%）、`prefill-2x4k-float16`（4.615%）。

**下一步**　1) 让上游修“标量块号+affine tile”codegen（循环外/static 会 AICORE 崩或静默算错，仅运行时 tl.range(num_stages=2) 正确），解锁 SEL=1 特化与外层 token 流水（未修正的 SEL=1 版 0.207ms，约 MBU 10.8%）；2) ragged（H_kv=2、D=128、SEL=8）仅 2048 token-kv 任务，考虑 split/合并；3) AIC↔AIV 跨迭代流水与小 dot 握手（4x2k AIC scalar 78.6%，per-token 3.4µs vs IR 0.47µs）；4) 4x2k/2x4k/ragged 需 1.7–3.2× 才追平 IR，0.47× 距 50% 目标仍远；5) 锁频窗口复测。

**提交说明**　OpenTileIR 路线（candidate 3 文件，Triton-Ascend 3.6.0 + OpenTileAS）：grid=(T/NT)*Hkv，一个 program 处理同 KV head 的 NT 个 token（8/8/7/4）；16 行 q 窗口、按 block_counts 运行时块循环加载连续 [BS,D] tile、QK/softmax/PV 两次 tl.dot；避免摊平 SEL*BS 的逐行 gather。卡点：逐行 gather 退化；标量块号 affine tile 仅运行时 tl.range 正确；NT=16/32 超预算。官方 4/4 verify，max_abs_err 与 IR 逐例相同。3/15/1GiB、卡 6、load 100–140、NPU6 93°C，单一整轮 f：均值 MBU 5.3194%（IR 11.2009%，0.47×）；4x2k 7.93%/2x4k 4.62%/noncausal 4.74%/ragged 4.00%。限制：16 位、D≤128、官方四例；距 50% 远。

[本路线历史最佳 5.319%](https://github.com/Teeeio/advanced_compiler_agent/commit/ee516a18a67618cfcd5c93a65e43f790d542dacb)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 4/4 · MBU 5.319%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `prefill-2x4k-float16` | block_counts 8192×1 int32 · block_indices 8192×1×4 int32 · block_size=32 · is_causal=True · k 8192×1×64 float16 · o_slc 8192×16×64 float16 · offsets 3 int32 · q 8192×16×64 float16 · scale=0.1 · token_indices 8192×2 int32 · v 8192×1×64 float16 | 0.001953 | opentile | 485.028 | 4.615% | -45.385 |
| `prefill-4x2k-float16` | block_counts 8192×1 int32 · block_indices 8192×1×1 int32 · block_size=32 · is_causal=True · k 8192×1×64 float16 · o_slc 8192×16×64 float16 · offsets 5 int32 · q 8192×16×64 float16 · scale=0.1 · token_indices 8192×2 int32 · v 8192×1×64 float16 | 0.001953 | opentile | 281.548 | 7.928% | -42.072 |
| `prefill-noncausal-2x4k-float16` | block_counts 8190×1 int32 · block_indices 8190×1×4 int32 · block_size=32 · is_causal=False · k 8190×1×64 float16 · o_slc 8190×16×64 float16 · offsets 3 int32 · q 8190×16×64 float16 · scale=0.1 · token_indices 8190×2 int32 · v 8190×1×64 float16 | 0.0009766 | opentile | 472.998 | 4.736% | -45.264 |
| `prefill-ragged-bfloat16` | block_counts 1024×2 int32 · block_indices 1024×2×8 int32 · block_size=32 · is_causal=True · k 1024×2×128 bfloat16 · o_slc 1024×32×128 bfloat16 · offsets 3 int32 · q 1024×32×128 bfloat16 · scale=0.08838834764831845 · token_indices 1024×2 int32 · v 1024×2×128 bfloat16 | 0.01562 | opentile | 279.680 | 3.999% | -46.001 |

## 提交者的分析与经验

### NSAVarlenFwdOp · OpenTileIR 路线经验

### 优化原理

`NSAVarlenFwdOp`（manifest `attention.yaml`，ref `fla.ops.nsa.parallel.parallel_nsa_fwd`；
官方 workload `workloads/attention/nsa.py::NSAFwdWorkload`）是 packed varlen 的
块稀疏 attention。**算子本身不含 top-k 选择**：workload 预先算好每个
`(token, kv_head)` 的 `block_indices[T_q,H_kv,SEL]`（块号相对本序列，升序，`T_q` 为
"none" 哨兵）与 `block_counts[T_q,H_kv]`（有效块前缀长度）。输入
`q[T_q,H,D]`、`k/v[T_q,H_kv,D]`（GQA `G=H/H_kv`）、`block_indices`、`block_counts`、
`offsets[N+1]`、`token_indices[T_q,2]=(seq_id, 序列内位置)`；参数
`is_causal/scale/block_size`；唯一输出 `o_slc[T_q,H,D]`（同 dtype）。计算：对
`s<block_counts` 的块，`pos=block_indices[s]*block_size+j`、`row=offsets[seq]+pos`，
causal 可见 `pos<=qpos`、noncausal 可见 `pos<seq_len`；`scores=scale*q[h]·k[row,hkv]`
（fp32 softmax）→ `o[h]=Σp·v[row,hkv]`；无可见 key 的 token 输出 0。四例：
`prefill-4x2k-float16`（T=8192,H=16,H_kv=1,D=64,SEL=1,causal,fp16,scale=0.1）、
`prefill-2x4k-float16`（T=8192,H=16,H_kv=1,D=64,SEL=4,causal,fp16）、
`prefill-noncausal-2x4k-float16`（T=8190,SEL=4,非 causal,seq 4000/4190）、
`prefill-ragged-bfloat16`（T=1024,H=32,H_kv=2,D=128,SEL=8,causal,bf16,seq 257/767,
scale=1/sqrt(128)）；`block_size=32`。容差 `Exact`（fp16 1e-3、bf16 1.6e-2）。

本包按用户指令（未达标算子切 OpenTileIR）改用 **OpenTileIR/Triton** 路线；旧 AscendNPU-IR
包（`candidate/` 10 文件 = 9 个 .py + README，4 例均值 MBU 11.2009%/MFU 3.2975%）备份在
`runs/backup-nsa-ir-20261230/`，试点目录归档在 `runs/ot-nsa-candidate_ot-20261230/`。
实现是 `candidate/nsa_varlen.py` 的**单个 `@triton.jit` kernel** + `candidate/opentile_runner.py`：

- 一个 program 负责**同一 KV head 的 `NT` 个连续 packed token**，
  `grid=(T_q//NT)*H_kv`；wrapper 取不超过 8 且整除 `T_q` 的最大 `NT`（`D>64` 或 `SEL>=8`
  上限 4）⇒ 四例为 **8 / 8 / 7 / 4**。NT pack 摊薄 per-program 固定开销：4x2k 从
  `NT=1` 的 1.107 ms 降到 `NT=8` 的 0.281 ms（3.94×）。
- 每 token：加载 `BM=max(16,next_pow2(G))` 行 q 窗口（四例 `G=16` 恰无填充）；
  对 `block_counts` 做**运行时** `tl.range(0,count,num_stages=2)`；每块用标量块号定位
  连续 `[BS,D]` K/V tile；`tl.dot` QK → 行 mask（-1e30）→ fp32 online softmax →
  `p.to(dtype)` → `tl.dot` PV；`l==0` 写 0。`SEL/BS/D/scale/is_causal/NT` constexpr，
  metadata 动态。causal 用 `bos=t-qpos`（packed 下 `t=bos+qpos`），不读 `offsets`；
  noncausal 才读 `offsets[seq], offsets[seq+1]`。
- **OpenTileAS 3.6.0 codegen 卡点（本轮实测，`scratch-ot-nsa/`）**：
  1) 逐行 gather 进 dot 退化：把 `SEL*BS` 槽位摊平、按
     `block_indices[s]*BS+j` 逐行 gather K/V 的版本**正确但极慢**（4x2k 49.4 ms，约
     350× IR；2x4k 133.5 ms）——被降成逐元素标量 GM 访存；按块加载连续 tile 后 4x2k
     1.1 ms（pack 前）。
  2) **标量块号 + 连续 `[BS,D]` affine tile 只在运行时**
     `tl.range(..., num_stages=2)` **循环里正确**：循环外带 clamp → `AICORE exception`
     （`rtStreamSynchronize 0x7bc87`），不带 clamp → 静默算错（随机 token，不可复现）；
     `tl.static_range` 展开同错；去掉内层块循环、外层 token 流水的 SEL=1 特化
     （0.207 ms）也算错；外层 `tl.range` + 内层块循环正确但 0.329 ms。故 SEL=1 也保留
     运行时块循环，且 K/V 地址不加 clamp。
  3) profiler（4x2k，pack 前）：1452.9 µs；AIC 1268.7 µs 中 **scalar 997.7 µs
     （78.6%）**、MTE2 321.0 µs、MAC 46.6 µs（3.7%）；AIV vec 12.3%。每 token 固定
     ~3.4 µs（IR ~0.47 µs），每多一个 selected block 只加 ~0.2 µs。
- 边界：只支持 16 位 q/k/v、`D<=128`、`block_size` 为 >=16 的 2 的幂、`G<=BM`；
  四例之外可运行（NT 自动回退到整除 `T_q`），未做额外官方 verify；无通用 fallback。

### 实测结果

**正确性：官方 4/4 verify 通过**（采用轮 `runs/ot-nsa-measure4-20261230f`：
`passed=4 failed=0 source_changed=false`；最终目录复验
`runs/ot-nsa-verify4-20261230g` 同为 4/4）。官方
`NSAFwdWorkload.verification` 是 `Exact()`（fp16 `rtol=atol=1e-3`、bf16 `1.6e-2`），
覆盖唯一输出 `o_slc`；**无本地参考桩、未改容差**，`checked_outputs=total_outputs=1`。
逐例 `max_abs_err` 与 IR 提交完全相同：
`prefill-4x2k-float16` 0.001953125、`prefill-2x4k-float16` 0.001953125、
`prefill-noncausal-2x4k-float16` 0.0009765625、`prefill-ragged-bfloat16` 0.015625。

计时用官方 `ProfilerTimer`（3 warmup / 15 repeats / 1 GiB flush、
`mean_device_busy_union_ms`），卡 6，`development-only-unlocked`；主机共享（load average
~100–140，NPU6 温度 ~93°C）。采用**单一整轮 f**（无逐例拼接；同代码 d/e 为 5.3062% /
5.3147%，逐例差 <0.1%）。逐例（latency_ms / MBU / MFU / max_abs_err）：

| 官方 case | latency_ms | MBU | MFU | max_abs_err |
|---|---:|---:|---:|---:|
| `prefill-4x2k-float16` | 0.281548 | 7.928% | 1.000% | 0.001953125 |
| `prefill-2x4k-float16` | 0.485028 | 4.615% | 1.469% | 0.001953125 |
| `prefill-noncausal-2x4k-float16` | 0.472998 | 4.736% | 1.521% | 0.0009765625 |
| `prefill-ragged-bfloat16` | 0.279680 | 3.999% | 1.896% | 0.015625 |

**4 例等权均值 MBU 5.3194% / MFU 1.4713%**（目标 50，0/4 达标）。IR 前提交 11.2009% /
3.2975% 是另一时间窗的冻结读数，只能结论为**本路线为 IR 的 ~0.47×**。全部 15 样本逐例
保留，逐例 max/median ≤1.01，无离群删除；`results.jsonl` 的
`params/flops/declared_bytes` 取 fork `scripts/stages/cases.json`。单核占比（4x2k，pack 前）
见上：AIC scalar 78.6%，瓶颈是 per-token 的标量+MTE+握手延迟链，而非 MAC。

### 局限与回退

- **性能**：均值 MBU 5.32%，IR 0.47×，距 50% 很远；这是“第一个正确的 OpenTileIR 基线”，
  按用户指令切路线，不代表已具备 S4 条件。A/B：NT=2/4/8（4x2k）1.498*/0.371/**0.281** ms，
  NT=16/32 为 1.97/2.09 ms（展开超预算）；外层 runtime token 循环 0.329 ms；
  SEL=1 去内层块循环 0.207 ms 但**算错**；noncausal NT=7 采用、NT=10 为 4.44 ms；
  ragged NT=2/4/8 为 0.282/**0.280**/0.303 ms；`num_warps`=2/8、`pipe_stages`=1/3
  在 NT=8 下 ±1% 内无收益。
- **覆盖**：只完整支持 16 位、`D<=128`、`BS>=16` 的 2 的幂、`G<=BM`；四例之外的形状
  NT 自动回退但未验证。
- **测量噪声**：`development-only-unlocked`、guard 旁路、`--no-baseline`；主机 load
  ~100–140、NPU6 93°C；采用单一整轮，无逐例拼接；锁频窗口未做。
- **工具链**：依赖 `ot-950-dev` 现有 OpenTileAS/OpenTileConverter（未改未重编）；
  “标量块号 + affine tile”的 codegen 与 AIC↔AIV 握手是下一阶段主要障碍。
- **回退**：`runs/backup-nsa-ir-20261230/` 是切换前 IR 提交包（`candidate/` 10 文件 +
  `results.jsonl`/`environment.json`/`submission.json`/`experience.md` + 逐文件 sha），
  整目录复制回 `operators/NSAVarlenFwdOp/submission/` 即可回退 AscendNPU-IR（11.2009%）。

### 下一步

1. 让上游修“标量块号 + affine tile”的 codegen（循环外/static 会 AICORE 崩或静默算错，
   仅运行时 `tl.range` 正确），解锁 SEL=1 特化与外层 token 流水：未修正的 SEL=1 版已是
   0.207 ms（约 MBU 10.8%，4x2k）。
2. ragged（`H_kv=2`、`D=128`、`SEL=8`）只有 2048 个 token-kv 任务，考虑 split-KV/合并或
   增大任务数（OpenTileAS 的跨核 sync 校验此前在 MLA 上挡过 split）。
3. AIC↔AIV 跨迭代流水与小 dot 握手：4x2k 的 AIC scalar 78.6%、per-token ~3.4 µs
   （IR ~0.47 µs），需要编译器支持跨迭代重叠或给出可复用的流水写法。
4. 预排连续 tile 的两阶段方案（额外 HBM 流量）未试；2x4k/noncausal 每 block 增量只有
   ~0.2 µs，主要缺口仍是 per-token 固定开销。
5. 4x2k/2x4k/ragged 需 1.7–3.2× 才追平 IR，0.47× 距 50% 目标仍远；干净/锁频窗口复测。
