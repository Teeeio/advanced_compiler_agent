# Mamba2FwdOp · OpenTileIR 路线经验

## 优化原理

`Mamba2FwdOp` 是 Mamba-2 SSD forward（`workloads/mamba.py::mamba2_fwd_ref`，
manifest `mamba.yaml`）：`dt→softplus→clamp→dA=dt·A→chunk 内 cumsum`；
`w=exp(dA_end−dA)·dt`；`chunk_state[h]=Σq w·x·B`；`prev/s=scale·s+chunk_state`、
`final=s`；`y=exp(dA)·C@prev + Σ_{s≤q}(C·B)·exp(dA_q−dA_s)·dt_s·x_s`。
输入 `x[B,S,H,P]`(T)、`dt[B,S,H]`(fp32)、`A[H]`、`B/C[B,S,G,N]`(T)、可选 `dt_bias[H]`、
`initial_states[B,H,P,N]`(fp32)；输出 `y[B,S,H,P]` fp32 与 `final_states[B,H,P,N]` fp32。
官方 8 例：`mamba2-1p3b-float16`、`mamba2-1p3b-dt-bias-float16`、
`mamba2-1p3b-init-float16`、`mamba2-1p3b-dt-bias-init-float16`（H=64,S=8192,32 chunks）、
`mamba2-2p7b-bfloat16`、`mamba2-2p7b-dt-bias-bfloat16`、`mamba2-2p7b-init-bfloat16`、
`mamba2-2p7b-dt-bias-init-bfloat16`（H=80,S=2048,8 chunks）；Bsz=G=1、P=64、N=128、
Q=256、dt_softplus=True；容差 `Exact(atol=1e-2, rtol=1e-3)`（fp16）/
`Exact(atol=2e-2, rtol=1e-3)`（bf16）。

本包按用户指令（未达标算子切 OpenTileIR）改用 **OpenTileIR/Triton** 路线；旧 AscendNPU-IR
包（`candidate/` 23 个 .py + 4 个材料，均值 MBU 49.538%）备份在
`runs/backup-mamba2-ir-20261230/`，试点目录归档在
`runs/ot-mamba2-candidate_ot-20261230/`。实现是 `candidate/mamba2.py` 的 9 个
`@triton.jit` 内核 + `candidate/opentile_runner.py`：

- `_prep_kernel`（grid=`B*H*NC`）：dt+bias→softplus→clamp→`dA=dt·A`→`tl.cumsum`；写
  `dA_cs`/`dt_out`/`w`/`exp(dA)`/`scale`（fp32，`[B,H,NC,Q]`）。
- `_xt_kernel`（grid=`B*H*NC`）：`x[B,S,H,P]` → `xt[B,H,S,P]` fp16（行连续）。
- `_btrans_kernel`（`B*NC*G×(Q/128)`）：`B` → `Bt[B,NC,G,N,Q]` fp16。
- `_coupling_kernel`（`B*NC*G×(Q/BQ)`）：`cb=tril(C Bᵀ)`，存 `BQ×BQ` 连续块
  `[B,NC,G,Q/BQ,Q/BQ,BQ,BQ]`（G=1 时组共享）。
- `_chunk_state_kernel`（`B*H*NC`）：`chunk_stateᵀ[N,P]=Bt[N,Q]@(w·x)[Q,P]` → fp16。
- `_passing_kernel`（`B*H×(N/16)`）：逐 chunk `s=scale·s+cs`；`prev` fp16、`final` fp32；
  `initial_states` 先转置成 `[N,P]`。
- `_y_kernel`（`B*H*NC×(Q/BQ)`）：`y_hist=dot(C,prev)·exp(dA)`；
  `y_intra=dot(lcb,x)`（`lcb[q,s]=cb·exp(dA_q−dA_s)·dt_s`，mask `s≤q`）；写 y fp32。
- `_transpose_kernel`（`B*H`）：只用于 `initial_states [P,N]→[N,P]` 与
  `final [N,P]→[P,N]`。

要点：

- 状态用**转置布局 `[N,P]`**，热路径全是行主序 `tl.dot(A,B)`，无 `tl.trans`；
  dot 操作数统一 fp16（bf16 输入 kernel 内 `.to(tl.float16)` 提升），fp32 累加。
- **decay**：s 块严格低于 q 块时用 `exp(dA_q−dA_ref)·exp(dA_ref−dA_s)`（`dA_ref`=s 块末行，
  两因子都 ≤1，`min(·,0)` 只是保险）；对角块用带 mask 的直接 `exp(min(dA_q−dA_s,0))`。
  官方输入的 chunk 内累计衰减极大（`|dA_cs|` 最大 452–622，128 行块内最大 232–318），
  所以对角块不能因子分解（用块末行当参考会溢出成 inf/0 相乘）。
- **OpenTileAS 约束（本轮新发现）**：2-D load 的行跨度若不等于 tile 宽度（如 `x[S,H,P]`
  里固定 head 的 `[Q,P]`），**直接**喂 `tl.dot` 正常（coupling 的 `Bt` 子块即如此），但
  **先经过向量算术再进 dot** 会在 grid>1 时算错（H=1 对、H≥2 全错；probe11）。因此 x
  物化 `xt`、cb 分块存储，保证所有“向量算术后进 dot”的操作数都是连续 tile。
- 精度：`cb`/`cs`/`prev` fp16，`dA_cs`/`w`/`exp(dA)` fp32，状态递推/累加 fp32；
  实测 `max_abs_err` 1.02e-4–2.84e-4，与 IR 前提交同量级或更好。
- 边界：`S%Q==0`、`Q%128==0`、`P%16==0`、`N%16==0`、`G==1`、A≤0，否则
  `NotImplementedError`；无通用 fallback。
- env 可调（A/B 用，默认即采用值）：`OTM2_BQ`/`OTM2_BS`（默认 128）、`OTM2_BN`（16）、
  `OTM2_QT`（Q）、`OTM2_WARPS`（4）。

## 实测结果

**正确性：官方 8/8 verify 通过**（采用轮 `runs/ot-mamba2-measure8-20261230c`，
`result.json: passed=8 failed=0 source_changed=false`；最终 3 文件复验
`runs/ot-mamba2-verify8-20261230d` 同为 8/8）。官方
`workloads.mamba.mamba2_verification` 是 `Exact(atol=1e-2, rtol=1e-3)`（fp16）/
`Exact(atol=2e-2, rtol=1e-3)`（bf16），覆盖 `y` 与 `final_states` 两个输出；**无本地
参考桩、未改容差**，`checked_outputs=total_outputs=2`。逐例 `max_abs_err`：1p3b 1.09e-4 /
1.54e-4 / 1.11e-4 / 2.84e-4，2p7b 1.23e-4 / 2.33e-4 / 1.02e-4 / 1.22e-4。

计时用官方 `ProfilerTimer`（3 warmup / 15 repeats / 1 GiB flush、
`mean_device_busy_union_ms`），卡 4，`development-only-unlocked`；主机共享（load average
~167，卡 4 有其他 agent 占用）。采用**单一整轮 c**（无逐例拼接）：

| 官方 case | latency_ms | MBU | max_abs_err |
|---|---:|---:|---:|
| `mamba2-1p3b-float16` | 1.700321 | 7.71% | 1.09e-4 |
| `mamba2-1p3b-dt-bias-float16` | 1.428651 | 9.17% | 1.54e-4 |
| `mamba2-1p3b-init-float16` | 1.386153 | 9.55% | 1.11e-4 |
| `mamba2-1p3b-dt-bias-init-float16` | 1.362133 | 9.72% | 2.84e-4 |
| `mamba2-2p7b-bfloat16` | 0.424134 | 9.91% | 1.23e-4 |
| `mamba2-2p7b-dt-bias-bfloat16` | 0.498896 | 8.42% | 2.33e-4 |
| `mamba2-2p7b-init-bfloat16` | 0.427777 | 10.21% | 1.02e-4 |
| `mamba2-2p7b-dt-bias-init-bfloat16` | 0.428609 | 10.19% | 1.22e-4 |

**8 例等权均值 MBU 9.3599%**（目标 90，0/8 达标）。同代码另一整轮 b 为 8.94%
（两轮逐例差 ≤15%，无单轮全干净数据）；首版（BQ=BS=64）为 5.65%（轮 a）。IR 前提交
49.538% 是另一时间窗的冻结读数，只能结论为**本路线为 IR 的 ~0.19×**。全部 15 样本逐例
保留在采用轮 `results.jsonl`，无离群删除。

单核分解（`scratch-ot-mamba2/timing.py`，非官方 timer，仅比例）：1.3b / 2.7b 的
y 内核占 ~72% / ~58%，xt ~12% / ~6%，prep 3–4%，chunk_state 4–6%，passing 3–7%，
其余 1–4%。y 的有效访存约 0.7 GB/1.3b（`cb` 128 KB + `C` 64 KB 每 head 每 chunk 重复读
G=1 组共享数据，`x` 还因 q-block 拆分有 1.5× 读放大）。

## 局限与回退

- **性能**：均值 MBU 9.36%，IR 0.19×，距 90% 很远；这是“第一个正确的 OpenTileIR 基线”，
  按用户指令切路线，不代表已具备 S4 条件。A/B：BQ 64→128 稳定 1.4–1.5×（采用）；
  warps=8 在 1.3b 大回归；QT/BN 噪声内；head 合并 HB=2+BQ=128 编译失败，HB=2+BQ=64
  比 HB1+BQ64 快 1.1–1.3× 但不优于 HB1+BQ128。
- **覆盖**：只官方 8 例形状（G=1、Q=256、P=64、N=128、A≤0），无通用 fallback。
- **测量噪声**：`development-only-unlocked`、guard 旁路、`--no-baseline`；主机 load ~167、
  卡 4 有外部占用（`npu-smi` 无进程但 HBM ~7.9 GB，小脚本出现过 acln/rtStreamSynchronize
  报错），两轮均值 8.94%/9.36%，没有单轮全干净数据；正式对比需锁频/干净窗口重测。
- **工具链**：依赖 `ot-950-dev` 现有 OpenTileAS/OpenTileConverter 构建（未改未重编）；
  OpenTileAS 的 strided-tile layout 传播、小 dot 的 AIC↔AIV 握手是下一阶段主要障碍。
- **回退**：`runs/backup-mamba2-ir-20261230/` 是切换前 IR 提交包（`candidate/` 23 文件 +
  `results.jsonl`/`environment.json`/`submission.json`/`experience.md` + 逐文件 sha），
  整目录复制回 `operators/Mamba2FwdOp/submission/` 即可回退到 AscendNPU-IR（49.538%）。

## 下一步

1. **y 内核 head 合并**（G=1 时 `C`/`cb` 组共享，1.3b 约 400 MB 可省 3/4）：HB=2+BQ=128
   因 2 个 `[128,64]` f32 累加器 + decay tile 编译失败，需要降 BQ 或分块/降精度 decay。
2. **y 的 q-block 收进单 program**（s-block 外层）把 x 读放大 96→64 KB 并减少 program 数；
   **去/并 xt**（1.3b 约 0.3 ms）与小 kernel 合并（prep+xt 同 grid）。
3. 编译器侧：修 strided-tile layout 传播（当前只能物化）与小 dot 的 AIC↔AIV 握手开销
   （每个 `(h,c,qb)` 2–3 个 `[128,128]` dot）。
4. 90% 目标远未达（0.19× IR），先按 1–2 追到 0.5× 以上；干净/锁频窗口复测一轮。
