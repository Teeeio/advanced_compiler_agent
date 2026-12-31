# DeltaNetChunkFwdOp

[项目进度](../README.md) · [提交材料 3be13e9c](https://github.com/Teeeio/advanced_compiler_agent/tree/3be13e9c1c23c18e3c8570bedecef57fbeed4bff/operators/DeltaNetChunkFwdOp/submission) · 2026-12-31

[![DeltaNetChunkFwdOp · MBU 与用例覆盖](../versions/DeltaNetChunkFwdOp/3be13e9c1c23c18e3c8570bedecef57fbeed4bff.svg)](../versions/DeltaNetChunkFwdOp/3be13e9c1c23c18e3c8570bedecef57fbeed4bff.svg)

**自动摘录**　本轮　OpenTileIR 路线（candidate 3 文件：deltanet_chunk.py 两 Triton… · 下一步　1) 修 OpenTileAS 寄存器 loop-carried state 喂回 dot…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 wangyikang · OpenTileIR

**本轮验证**　共 9 例，正确性通过 9 例。

**平均 MBU 12.122%**，距 90% 目标还差 77.878 个百分点。

已测 9 例中，0 例的 MBU 达到 90%。最低的两例依次为 `train-4k-bfloat16`（8.071%）、`train-2k-float16`（8.074%）。

**下一步**　1) 修 OpenTileAS 寄存器 loop-carried state 喂回 dot 的误编译（chunk1 起错，o max 0.18；num_stages=1 无效、multibuffer=False 挂死），当前让 h 走 S 全局内存；2) 放宽跨核 event 槽位（10-dot Neumann 展开 events=52 编译失败）；3) chunk 并行扫描/三角逆分块/去 S 往返以提速（scan 仅 16/32 task、串行）；4) 90% 目标远未达，先等编译器修复；5) 锁频窗口复测。

**提交说明**　OpenTileIR 路线（candidate 3 文件：deltanet_chunk.py 两 Triton 内核 + opentile_runner.py + README；Triton-Ascend 3.6.0 + OpenTileAS）：prep（grid=B*H*NC）Gram+A^{-1} 5 级重复平方（runtime 循环，fp16 dot/fp32 累加）算 Aw/Au/w/u；scan（B*H*(DV/VB)，VB=32/64）沿 chunk 串行 5 dot，state 走 S 全局内存。官方 workload 为 Partial(1) 只判 o，9/9 复合 verify（o 官方；S/Aw/Au/w/u 对仓内 fp32 参考），max_abs_err fp16 1.22e-4/bf16 9.77e-4。3/15/1GiB、卡 5、未锁频、load 178-225；采用轮 d：9 例等权均值 MBU 12.122%（四轮 11.435/11.512/9.679/12.122；IR 前提交 10.0046%）；prep/scan 约 53/47。

[本路线历史最佳 12.122%](https://github.com/Teeeio/advanced_compiler_agent/commit/3be13e9c1c23c18e3c8570bedecef57fbeed4bff)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 9/9 · MBU 12.122%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deltanet-1.3b-train-bfloat16` | Au 1×16×256×64 bfloat16 · Aw 1×16×256×64 bfloat16 · S 1×16×5×128×128 float32 · beta 1×16×256 bfloat16 · chunk_size=64 · k 1×16×256×128 bfloat16 · o 1×16×256×128 bfloat16 · q 1×16×256×128 bfloat16 · u 1×16×256×128 bfloat16 · v 1×16×256×128 bfloat16 · w 1×16×256×128 bfloat16 | 0.0009766 | opentile | 47.594 | 16.535% | -73.465 |
| `train-16k-bfloat16` | Au 2×4×16384×64 bfloat16 · Aw 2×4×16384×64 bfloat16 · S 2×4×257×64×64 float32 · beta 2×4×16384 bfloat16 · chunk_size=64 · k 2×4×16384×64 bfloat16 · o 2×4×16384×64 bfloat16 · q 2×4×16384×64 bfloat16 · u 2×4×16384×64 bfloat16 · v 2×4×16384×64 bfloat16 · w 2×4×16384×64 bfloat16 | 0.0009766 | opentile | 863.610 | 12.170% | -77.830 |
| `train-16k-float16` | Au 2×4×16384×64 float16 · Aw 2×4×16384×64 float16 · S 2×4×257×64×64 float32 · beta 2×4×16384 float16 · chunk_size=64 · k 2×4×16384×64 float16 · o 2×4×16384×64 float16 · q 2×4×16384×64 float16 · u 2×4×16384×64 float16 · v 2×4×16384×64 float16 · w 2×4×16384×64 float16 | 0.0001221 | opentile | 737.096 | 14.259% | -75.741 |
| `train-2k-bfloat16` | Au 2×4×2048×64 bfloat16 · Aw 2×4×2048×64 bfloat16 · S 2×4×33×64×64 float32 · beta 2×4×2048 bfloat16 · chunk_size=64 · k 2×4×2048×64 bfloat16 · o 2×4×2048×64 bfloat16 · q 2×4×2048×64 bfloat16 · u 2×4×2048×64 bfloat16 · v 2×4×2048×64 bfloat16 · w 2×4×2048×64 bfloat16 | 0.0009766 | opentile | 117.306 | 11.261% | -78.739 |
| `train-2k-float16` | Au 2×4×2048×64 float16 · Aw 2×4×2048×64 float16 · S 2×4×33×64×64 float32 · beta 2×4×2048 float16 · chunk_size=64 · k 2×4×2048×64 float16 · o 2×4×2048×64 float16 · q 2×4×2048×64 float16 · u 2×4×2048×64 float16 · v 2×4×2048×64 float16 · w 2×4×2048×64 float16 | 0.0001221 | opentile | 163.604 | 8.074% | -81.926 |
| `train-4k-bfloat16` | Au 2×4×4096×64 bfloat16 · Aw 2×4×4096×64 bfloat16 · S 2×4×65×64×64 float32 · beta 2×4×4096 bfloat16 · chunk_size=64 · k 2×4×4096×64 bfloat16 · o 2×4×4096×64 bfloat16 · q 2×4×4096×64 bfloat16 · u 2×4×4096×64 bfloat16 · v 2×4×4096×64 bfloat16 · w 2×4×4096×64 bfloat16 | 0.0009766 | opentile | 326.313 | 8.071% | -81.929 |
| `train-4k-float16` | Au 2×4×4096×64 float16 · Aw 2×4×4096×64 float16 · S 2×4×65×64×64 float32 · beta 2×4×4096 float16 · chunk_size=64 · k 2×4×4096×64 float16 · o 2×4×4096×64 float16 · q 2×4×4096×64 float16 · u 2×4×4096×64 float16 · v 2×4×4096×64 float16 · w 2×4×4096×64 float16 | 0.0001221 | opentile | 192.012 | 13.717% | -76.283 |
| `train-8k-bfloat16` | Au 2×4×8192×64 bfloat16 · Aw 2×4×8192×64 bfloat16 · S 2×4×129×64×64 float32 · beta 2×4×8192 bfloat16 · chunk_size=64 · k 2×4×8192×64 bfloat16 · o 2×4×8192×64 bfloat16 · q 2×4×8192×64 bfloat16 · u 2×4×8192×64 bfloat16 · v 2×4×8192×64 bfloat16 · w 2×4×8192×64 bfloat16 | 0.0009766 | opentile | 457.515 | 11.495% | -78.505 |
| `train-8k-float16` | Au 2×4×8192×64 float16 · Aw 2×4×8192×64 float16 · S 2×4×129×64×64 float32 · beta 2×4×8192 float16 · chunk_size=64 · k 2×4×8192×64 float16 · o 2×4×8192×64 float16 · q 2×4×8192×64 float16 · u 2×4×8192×64 float16 · v 2×4×8192×64 float16 · w 2×4×8192×64 float16 | 0.0001221 | opentile | 389.000 | 13.520% | -76.480 |

## 提交者的分析与经验

### DeltaNetChunkFwdOp · OpenTileIR 路线经验

### 优化原理

`DeltaNetChunkFwdOp` 是 ungated chunked delta rule（`chunk_size=64`，BHSD）：
`q,k` 形状 `(B,H,S,DK)`、`v` 形状 `(B,H,S,DV)`、`beta` 形状 `(B,H,S)`，输出 6 个：
`o (B,H,S,DV)`、`S (B,H,NC+1,DK,DV)` fp32（每个 chunk 后的 state 栈，`S[...,0]=0`）、
`Aw/Au (B,H,S,BC)`（每个 chunk 的 `A^{-1}`）、`w (B,H,S,DK)`、`u (B,H,S,DV)`。
每个 chunk：`Gram=kk^T`、`A = I + tril(beta·Gram,-1)`、`A^{-1}`、`v_new = u - w h`、
`attn = tril(q k^T)`、`o = q h + attn v_new`、`h += k^T v_new`。官方 9 例：
`train-{2k,4k,8k,16k}-{bfloat16,float16}`（`B=2,H=4,DK=DV=64`）与
`deltanet-1.3b-train-bfloat16`（`B=1,H=16,S=256,DK=DV=128`）。

本包按用户指令（未达标算子切 OpenTileIR）改用 **OpenTileIR/Triton** 路线；旧 AscendNPU-IR 包
（10 文件，均值 MBU 10.0046%）备份在 `runs/backup-dnchunk-ir-20261230/`，试点目录归档在
`runs/ot-dnchunk-candidate_ot-20261230/`。实现是 `candidate/deltanet_chunk.py` 的两个
`@triton.jit` 内核 + `candidate/opentile_runner.py`：

- `_prep_kernel`（grid=`B*H*NC`，一个 program 一个 chunk）：`Gram=kk^T`（fp16 dot、fp32 累加）、
  `N=tril(beta[:,None]*Gram,-1)`、`A^{-1}=(I-N)(I+N^2)(I+N^4)(I+N^8)(I+N^16)(I+N^32)` 用
  runtime 循环 5 级重复平方（每级 2 个 64×64 dot，操作数 fp16、`P/Q` fp32），再算
  `w=A^{-1}(beta k)`、`u=A^{-1}(beta v)` 各 1 个 dot。bf16 输入也提升到 fp16 链（与 IR v6d 一致）。
  Neumann 链不静态展开是因为会撞 OpenTileAS 跨核 event 槽位（见「局限」）。
- `_scan_kernel`（grid=`B*H*(DV/VB)`，train `VB=32` → 16 task，1.3b `VB=64` → 32 task）：
  一个 program 一个 (head, value 列块)，沿 chunk 串行；每 chunk 5 个 dot
  （`w h`、`q k^T`、`q h`、`attn v_new`、`k^T v_new`）。**state 走 `S` 全局内存**：
  读 `S[...,c]`、写 `S[...,c+1]`（原因见「局限」）。形状全为 2 的幂，除 causal 三角外无 mask。
- `candidate/README.md` 记录复现环境、driver（`tools-dnchunk/measure_opentile.py`，复用官方
  `ProfilerTimer`，`--no-baseline`）、全部变体与负结果。

### 实测结果

**正确性：9/9 复合 verify 通过**（采用轮 `runs/ot-dnchunk-measure9-20261230d`，
`result.json: passed=9 failed=0 source_changed=false`）。官方
`workloads/linear_attention/deltanet.py::chunkwise_verification` 是
**`Partial(1, "chunk intermediates are not produced by the independent oracle")`**，只判 `o`；
官方 runner 要求 `checked_outputs == total_outputs` 会直接失败。因此本地驱动在官方
`workloads.numerics.verify`（`o` + 输入保持）之外，用仓内参考 helper
（`prepare_wy_repr_deltanet_torch`、`compute_w_u_torch`）与 `kernel2_deltanet_torch` 同款 state
递推在 CPU fp32 构造 `S/Aw/Au/w/u` 参考，按官方容差（fp16 2e-2 / bf16 5e-2）比对 5 个输出；
`results.jsonl` 记 `checked_outputs=6/total_outputs=6`，并在 `correctness` 块保留
`official_partial_o`、`local_five`、`per_output_max_abs_err`、`tolerance`。**这是 1 个官方 +
5 个本地参考的复合判定，不是官方 6 输出判定**，已在 `environment.json.correctness_note`、
`result` 行与 README 披露。官方 `o` 的 `max_abs_err`：fp16 **1.22e-4**、bf16 **9.77e-4**
（IR 前提交 16k-bf16 为 1.65e-3、16k-fp16 为 1.86e-4）。

计时用官方 `ProfilerTimer`（3 warmup / 15 repeats / 1 GiB flush，`mean_device_busy_union_ms`），
卡 5，`development-only-unlocked`；主机共享，测量时 load average 178–225。采用轮 d（单一整轮）：

| 官方 case | latency_ms | MBU | max_abs_err |
|---|---:|---:|---:|
| `deltanet-1.3b-train-bfloat16` | 0.047594 | 16.53% | 9.77e-4 |
| `train-16k-bfloat16` | 0.863610 | 12.17% | 9.77e-4 |
| `train-16k-float16` | 0.737096 | 14.26% | 1.22e-4 |
| `train-2k-bfloat16` | 0.117306 | 11.26% | 9.77e-4 |
| `train-2k-float16` | 0.163604 | 8.07% | 1.22e-4 |
| `train-4k-bfloat16` | 0.326313 | 8.07% | 9.77e-4 |
| `train-4k-float16` | 0.192012 | 13.72% | 1.22e-4 |
| `train-8k-bfloat16` | 0.457515 | 11.50% | 9.77e-4 |
| `train-8k-float16` | 0.389000 | 13.52% | 1.22e-4 |

**9 例等权均值 MBU 12.1224%**（目标 90，0/9 达标；IR 前提交 10.0046%）。同代码四轮整轮均值
11.435 / 11.512 / 9.679（主机噪声轮）/ 12.122；四轮合并按例 11.187%、按例中位数 11.529%。
逐例逐轮抖动 ±50%（如 `train-2k-float16` 0.1018–0.1636 ms），只能结论为**同一量级、聚合略好**，
不能声称稳定超过 IR。事件计时（非官方 timer，仅比例）：`train-16k-float16` prep 0.473 / scan
0.422 ms；`train-2k-float16` prep 0.147 / scan 0.112；`deltanet-1.3b-train-bfloat16` prep 0.082 /
scan 0.071——两内核约各占一半。全部 15 样本逐例保留在采用轮 `results.jsonl`，无离群删除。

### 局限与回退

- **两个编译器卡点**（本轮都有实际错误输出/编译失败）：
  1) **寄存器 loop-carried state 喂回 dot 被误编译**：`h` 作为 loop-carried 张量每轮 cast 后
     作 dot 操作数、又由 dot 结果更新，则 chunk 0 正确、chunk 1 起数值错误（`o` max_abs_err
     0.18）；`tl.range(..., num_stages=1)` 无效；`multibuffer=False` 启动后 aicore timeout
     （挂死）。绕法：state 走 `S` 全局内存每轮 load/store（已用）。
  2) **跨核 event 槽位**：把 10 个 dot 的 Neumann 链静态展开（`tl.static_range`）→
     `_prep_kernel` 编译失败 `cross-core Event requires more physical slots than available;
     events=52, edges=1326, matched rounds=26, reuse probes=1`。改 runtime 循环后编译通过，
     但 `A^{-1}` 仍需 13 个 dot/chunk。
- **性能结构**：scan 跨 chunk 有状态递推，train 例 `B*H=8`、`VB=32` 只 16 task（1.3b 32 task），
  28 核吃不满；`VB=16` 实测更慢（1.3b 0.077 ms、16k 1.17 ms），`VB=64` 在 train 例与 32 持平、
  1.3b 优于 32（0.048 vs 0.056）。prep/scan 约 53%/47%。
- **协议与噪声**：`development-only-unlocked`（卡 5 无锁频/无独占）；四轮整轮均值 11.19–12.12%，
  逐例受主机 load 影响大。正式评审前应在锁频/独占窗口复测。
- **正确性口径**：官方只判 `o`，其余 5 个输出是本地 fp32 参考；正式验收需官方 oracle 补全。
- **范围**：只覆盖官方 9 例形态（`S % 64 == 0`、`DK/DV ∈ {64,128}`）；未做通用 `chunk_size`
  或非对齐 mask。未使用 0/1/2/3/4/6 卡。
- **回退**：本路线把 `candidate/` 整体替换为 3 个文件（`deltanet_chunk.py`、
  `opentile_runner.py`、`README.md`），没有环境门；要回到 AscendNPU-IR 直接恢复
  `runs/backup-dnchunk-ir-20261230/` 下的 candidate（10 文件）/results/environment/submission/
  experience 即可（逐文件 sha 见该目录 `candidate_sha256.txt`）。试点目录
  `runs/ot-dnchunk-candidate_ot-20261230/` 保留。

### 下一步

1. 修 OpenTileAS 对**寄存器 loop-carried state 喂回 dot** 的误编译（或给合法写法），
   修好后 scan 可省掉每 chunk 一次全局 load/store，并能做跨迭代流水；顺带查清
   `multibuffer=False` 的 aicore timeout。
2. 放宽**跨核 event 槽位**（或允许静态展开复用），让 10-dot Neumann 链直接展开、并支持
   prep 的配对 gemm/三角逆分块（32/16 块）减少 dot 数。
3. 性能方向：chunk 并行扫描（两遍/分块 scan）、消除 S 往返、scan 在 DK 上 split（需跨核归约，
   大概率会撞跨核 sync，参考 MLAPaged split-KV）；当前 0/9 达标（12.12% vs 90），本代工具链
   不宜按达标投入。
4. 在锁频/独占窗口用官方 runner 复测 9 例并把 protocol 升级；同窗复测批次噪声。
5. 官方 `chunkwise_verification` 补齐 6 输出 oracle（工作负载已有 helper），合入后把
   `results.jsonl` 的复合口径换成官方全量判定并去掉本地参考。
