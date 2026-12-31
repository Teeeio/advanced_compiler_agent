# Mamba2FwdOp · OpenTileIR 候选（candidate/，提交包已切 OpenTileIR 路线）

路线：**OpenTileIR**（Triton-Ascend 3.6.0 + OpenTileAS/OpenTileConverter，
`/home/l00970450/ot-950-dev`）。2026-12-30 按用户指令（未达标算子切 OpenTileIR）把本算子
提交包从 AscendNPU-IR 切到 OpenTileIR；切换前的 IR 包（`candidate/` 23 个 .py + 4 个材料，
8 例等权均值 MBU 49.538%）备份在 `runs/backup-mamba2-ir-20261230/`，试点目录
`candidate_ot/` 归档在 `runs/ot-mamba2-candidate_ot-20261230/`。`submission.json` 的
route=OpenTileIR；`results.jsonl` 采用单一整轮 `runs/ot-mamba2-measure8-20261230c`
（8 例 measured，等权均值 MBU **9.3599%**；同代码另一整轮 b 为 8.94%；IR 对比是另一个
时间窗的 49.538%，只能作参照）。只用卡 4、主机 load average 167、卡 4 有外部占用、
`development-only-unlocked`；**未 push、未提 PR**。

语义：Mamba-2 SSD forward（`mamba2_fwd_ref`，manifest `mamba.yaml: Mamba2FwdOp`）：
`dt→softplus→clamp→dA=dt·A→chunk 内 cumsum`；`w=exp(dA_end−dA)·dt`；
`chunk_state=Σq w·x·B`；`prev/s=scale·s+chunk_state`、`final=s`；
`y=exp(dA)·C@prev + Σ_{s≤q}(C·B)·exp(dA_q−dA_s)·dt_s·x_s`。输入 `x[B,S,H,P]`(T)、
`dt[B,S,H]`(fp32)、`A[H]`、`B/C[B,S,G,N]`(T)、可选 `dt_bias[H]`、`initial_states[B,H,P,N]`
（fp32）；输出 `y[B,S,H,P]` fp32 与 `final_states[B,H,P,N]` fp32。官方 8 例：
`mamba2-1p3b{-dt-bias,-init,-dt-bias-init}-float16`（H=64,S=8192,32 chunks）、
`mamba2-2p7b{-dt-bias,-init,-dt-bias-init}-bfloat16`（H=80,S=2048,8 chunks），
Bsz=G=1、P=64、N=128、Q=256、dt_softplus=True；容差
`Exact(atol=1e-2, rtol=1e-3)`（fp16）/`Exact(atol=2e-2, rtol=1e-3)`（bf16）。

## 实现（`mamba2.py`，9 个 `@triton.jit`）

fp32 累加；dot 操作数统一 fp16（bf16 输入 kernel 内 `.to(tl.float16)` 提升）：

| kernel | grid | 作用 |
|---|---|---|
| `_prep_kernel` | B·H·NC | dt+bias→softplus→clamp→dA→`tl.cumsum`；写 `dA_cs`/`dt_out`/`w`/`exp(dA)`/`scale`（fp32，`[B,H,NC,Q]`） |
| `_xt_kernel` | B·H·NC×(Q/QT) | `x[B,S,H,P]` → `xt[B,H,S,P]` fp16（行连续） |
| `_btrans_kernel` | B·NC·G×(Q/128) | `B` → `Bt[B,NC,G,N,Q]` fp16 |
| `_coupling_kernel` | B·NC·G×(Q/BQ) | `cb = tril(C Bᵀ)`，存 `BQ×BQ` 连续块 `[B,NC,G,Q/BQ,Q/BQ,BQ,BQ]` |
| `_chunk_state_kernel` | B·H·NC | `chunk_stateᵀ[N,P] = Bt[N,Q] @ (w·x)[Q,P]` → fp16 |
| `_passing_kernel` | B·H×(N/16) | 逐 chunk 递推；`prev` fp16、`final` fp32；init 先转置 |
| `_y_kernel` | B·H·NC×(Q/BQ) | `y_hist = dot(C,prev)·exp(dA)`；`y_intra = dot(lcb,x)`；写 y fp32 |
| `_transpose_kernel` | B·H | 仅 `initial_states [P,N]→[N,P]` 与 `final [N,P]→[P,N]` |

关键设计：

- **状态用转置布局 `[N,P]`**：热路径全是行主序 `tl.dot(A,B)`，无 `tl.trans`。
- **decay**：s 块严格低于 q 块时用 `exp(dA_q−dA_ref)·exp(dA_ref−dA_s)`（`dA_ref`=s 块末行，
  两因子都 ≤1）；对角块用带 mask 的直接 `exp(min(dA_q−dA_s,0))`。官方输入的 chunk 内累计
  衰减极大（`|dA_cs|` 最大 452–622，128 行块内最大 232–318），所以对角块不能因子分解。
- **精度**：`cb`/`cs`/`prev` fp16，`dA_cs`/`w`/`exp(dA)` fp32，状态递推/累加 fp32。
  实测 `max_abs_err` 1.02e-4–2.84e-4（IR 前提交 1.42e-4–2.34e-3）。
- **OpenTileAS 约束（本轮新发现，已规避）**：2-D load 的行跨度若不等于 tile 宽度（如
  `x[S,H,P]` 里固定 head 的 `[Q,P]`），**直接**喂 `tl.dot` 没问题，但**先经过向量算术再进
  dot** 会在 grid>1 时算错（H=1 正确、H≥2 全错；`scratch-ot-mamba2/probe11.py`）。因此 `x`
  物化 `xt`、`cb` 分块存储，保证所有“向量算术后进 dot”的操作数是连续 tile。
- **边界**：`S%Q==0`、`Q%128==0`、`P%16==0`、`N%16==0`、`G==1`、A≤0，否则
  `NotImplementedError`；无通用 fallback（只覆盖官方 8 例形状）。
- **可调项（env，仅 A/B 用，默认即采用值）**：`OTM2_BQ`/`OTM2_BS`（默认 128）、
  `OTM2_BN`（16）、`OTM2_QT`（Q）、`OTM2_WARPS`（4）。
- `opentile_runner.py`：`factory(op_name, case) → {"opentile": Implementation(run)}`；
  `run(*inputs)` 按签名顺序解包 7 个位置参数（缺失可选输入为 `None`），返回
  `(y, final_states)`，输入不修改；`chunk_size`/`dt_softplus` 取 `case.arguments`。

## 正确性（官方 verify，每例 2/2 输出）

官方 `benchmarks.ascend.runner.benchmark_case` + 官方 reference/容差，无本地参考桩、
未改容差。最终 3 文件复验 `runs/ot-mamba2-verify8-20261230d`：`passed=8 failed=0
source_changed=false`；计时采用轮同代码（`mamba2.py` sha `3d4413ed…`）。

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
| **8 例等权均值** | | **9.3599%** | |

## 性能与测量口径

- 采用轮 `runs/ot-mamba2-measure8-20261230c`（单一整轮；8 例 × 15 样本全保留，
  `records[i].latency_ms == samples_ms[i]`）；`results.jsonl` 由
  `tools-mamba2/assemble_openTile.py` 从该轮生成，`params/flops/declared_bytes` 取 fork
  `scripts/stages/cases.json`，MBU/MFU 按 1.6e12 / 378.4704e12 复算。
- 计时：官方 `ProfilerTimer`（3 warmup / 15 repeats / 1 GiB flush、
  `mean_device_busy_union_ms`），卡 4，`development-only-unlocked`（站点 guard 只认
  device-0，驱动里旁路；无锁频）。**主机 load average ~167，卡 4 有外部占用（npu-smi 无进程
  但 HBM ~7.9 GB，出现过 acln/rtStreamSynchronize 报错），没有单轮全干净数据**；同代码另一轮
  `measure8-20261230b` 均值 8.94%，两轮逐例差 ≤15%。首版（BQ=BS=64）为 5.65%
  （`measure8-20261230a`）。IR 前提交 49.538% 是另一时间窗的冻结读数，只能作参照（本路线
  ~0.19×）。
- 单核占比（`scratch-ot-mamba2/timing.py`，无 flush、仅比例；1.3b/2.7b）：y 72%/58%，
  xt 12%/6%，prep 3–4%，chunk_state 4–6%，passing 3–7%，coupling/btrans/transpose 1–4%。
  y 的流量约 0.7 GB/1.3b（`cb` 128 KB + `C` 64 KB 每 head 每 chunk 重复读组共享数据）。
- 负结果/坑：`num_warps=8` 在 1.3b 大回归；`OTM2_QT=64`、`OTM2_BN=32` 在噪声内；head 合并
  HB=2+BQ=128 编译失败，HB=2+BQ=64 比 HB1+BQ64 快 1.1–1.3× 但不优于 HB1+BQ128；纯
  `tl.dot`+store 的 kernel 编不过（缺 AIV 部分）；`tl.cumsum` 可用（误差 1.5e-5）。

## 环境、驱动与复现

- 环境：`venv-py3129`（Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 /
  Triton-Ascend 3.6.0 / TileLang 0.1.15）、CANN 9.2.0、DRIVER 26.2.rc1、
  `ASCEND_NPU_ARCH=dav-3510`、`OT_HOME=/home/l00970450/ot-950-dev`、
  `ASCEND_RT_VISIBLE_DEVICES=4`、`PYTHONDONTWRITEBYTECODE=1`。
- harness：`/home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950`
  （`9dfa451`）。
- 驱动：`tools-mamba2/measure_opentile.py`（从 `tools-ssd` 复制，未加算子特定桩）。
- 运行（卡 4）：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0 ASCEND_RUNTIME_ROOT=$ASCEND_HOME_PATH
export ASCEND_NPU_ARCH=dav-3510 OT_HOME=/home/l00970450/ot-950-dev
export PATH=$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=4        # 只用卡 4
REPO=/home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950
BASE=/home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission
CAND=$BASE/operators/Mamba2FwdOp/submission/candidate
DRV=$BASE/tools-mamba2/measure_opentile.py
cd "$REPO"
export PYTHONPATH="$CAND:$REPO/src:$REPO" PYTHONDONTWRITEBYTECODE=1
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python -B "$DRV" \
  --op Mamba2FwdOp --owner fanfangfei --factory opentile_runner:factory \
  --candidate-dir "$CAND" --module mamba2 --module opentile_runner \
  --run-dir /tmp/ot-mamba2-verify --verify-only --no-baseline
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python -B "$DRV" \
  --op Mamba2FwdOp --owner fanfangfei --factory opentile_runner:factory \
  --candidate-dir "$CAND" --module mamba2 --module opentile_runner \
  --run-dir /tmp/ot-mamba2-measure --no-baseline
```

## 局限、回退与下一步

- **局限**：只覆盖官方 8 例形状（G=1、Q=256、P=64、N=128）；`A≤0` 前提；无通用 fallback。
- **回退**：`runs/backup-mamba2-ir-20261230/` 是切换前 IR 提交包（含 `candidate/` 23 文件与
  4 个材料），整目录复制回去即可回退；`runs/ot-mamba2-candidate_ot-20261230/` 是试点目录。
- **下一步**（先追到 IR 的 0.5× 以上再谈性能）：y 内核 head 合并（G=1 时 `C`/`cb` 组共享，
  1.3b 约 400 MB 可省 3/4；HB=2 需降 BQ 或降精度/分块 decay）、y 的 q-block 收进单 program、
  去/并 xt（1.3b 约 0.3 ms）、小 kernel 合并；编译器侧需要修 strided-tile layout 传播与
  小 dot 的 AIC↔AIV 握手开销。
