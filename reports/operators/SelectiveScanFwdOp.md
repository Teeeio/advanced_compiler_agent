# SelectiveScanFwdOp

[项目进度](../README.md) · [提交材料 afdb7074](https://github.com/Teeeio/advanced_compiler_agent/tree/afdb7074d906ee26a4740041b0b7dcb898081484/operators/SelectiveScanFwdOp/submission) · 2026-12-31

[![SelectiveScanFwdOp · MBU 与用例覆盖](../versions/SelectiveScanFwdOp/afdb7074d906ee26a4740041b0b7dcb898081484.svg)](../versions/SelectiveScanFwdOp/afdb7074d906ee26a4740041b0b7dcb898081484.svg)

**自动摘录**　本轮　按用户指令切 OpenTileIR（原 IR 备份见 environment）。candidate/ 3 文件：单… · 下一步　1) 干净/锁频窗口重测 9 例（最好 locked-v1），替换采用轮；2)…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · OpenTileIR

**本轮验证**　共 9 例，正确性通过 9 例。

**平均 MBU 11.612%**，距 90% 目标还差 78.388 个百分点。

已测 9 例中，0 例的 MBU 达到 90%。最低的两例依次为 `mamba-130m-no-gate-float32`（2.334%）、`mamba-1.4b-prefill-bfloat16`（4.357%）。

**下一步**　1) 干净/锁频窗口重测 9 例（最好 locked-v1），替换采用轮；2) mamba-130m-no-gate-float32（0.20×，24 program）与 mamba-1.4b-prefill-bfloat16：N 维拆 2–4 个 program + fp32 y 部分和 workspace + 二次归约，预估 130m 2.3→6%、1.4b 4.4→7%；3) 减少每 token 的 VF 数/同步 flag（后端融合策略不可控，试表达式合并与 ns/lu 组合）；4) 补通用 masked fallback、非 2 幂 N、fp16/fp32 官方 verify；5) 回退：恢复 runs/backup-selscan-ir-20261230 后重跑 --seal。

**提交说明**　按用户指令切 OpenTileIR（原 IR 备份见 environment）。candidate/ 3 文件：单 kernel，状态 [N,DB]（DB=向量方向），DB 启发式 64/128/256；T>1 做 [B,T,D] 拷贝、T=1 零拷贝；A/init/final 连续读后 tl.trans。9/9 verify（2/2，误差同 IR）。单一整轮 runs/ot-selscan-measure9-20261230b（9 例 measured，15 样本全留，无 >1.5× 离群）：均值 MBU 11.612%、MFU 0.262%（IR 18.895%，0.614×）；decode-bf16 1.19×、grouped 1.13×，其余 0.20–0.84×。根因：逐 token 串行、每 (d,n,t) 一次 vexp、每 token 7 个 outlined VF、29 个 set/wait flag。限制：仅官方 9 例形状；N 非 2 幂抛 NotImplementedError；无 fallback；unlocked、卡 6、load 130–164。

[本路线历史最佳 11.612%](https://github.com/Teeeio/advanced_compiler_agent/commit/afdb7074d906ee26a4740041b0b7dcb898081484)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 9/9 · MBU 11.612%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `bare-scan-bfloat16` | A 2048×16 float32 · B_in 4×1×16×1024 bfloat16 · C_in 4×1×16×1024 bfloat16 · delta 4×2048×1024 bfloat16 · delta_softplus=True · final_states 4×2048×16 float32 · u 4×2048×1024 bfloat16 · y 4×2048×1024 bfloat16 · z 4×2048×1024 bfloat16 | 0.003906 | opentile | 712.289 | 5.969% | -84.031 |
| `grouped-state-bfloat16` | A 4096×32 float32 · B_in 8×8×32×2048 bfloat16 · C_in 8×8×32×2048 bfloat16 · D_in 4096 float32 · delta 8×4096×2048 bfloat16 · delta_bias 4096 float32 · delta_softplus=True · final_states 8×4096×32 float32 · u 8×4096×2048 bfloat16 · y 8×4096×2048 bfloat16 · z 8×4096×2048 bfloat16 | 0.03125 | opentile | 6383.803 | 5.467% | -84.533 |
| `mamba-1.4b-prefill-bfloat16` | A 4096×16 float32 · B_in 1×1×16×4096 bfloat16 · C_in 1×1×16×4096 bfloat16 · D_in 4096 float32 · delta 1×4096×4096 bfloat16 · delta_bias 4096 float32 · delta_softplus=True · final_states 1×4096×16 float32 · u 1×4096×4096 bfloat16 · y 1×4096×4096 bfloat16 · z 1×4096×4096 bfloat16 | 0.03125 | opentile | 1937.226 | 4.357% | -85.643 |
| `mamba-130m-no-gate-float32` | A 1536×16 float32 · B_in 1×1×16×4096 float32 · C_in 1×1×16×4096 float32 · D_in 1536 float32 · delta 1×1536×4096 float32 · delta_bias 1536 float32 · delta_softplus=True · final_states 1×1536×16 float32 · u 1×1536×4096 float32 · y 1×1536×4096 float32 | 1.013e-05 | opentile | 2041.583 | 2.334% | -87.666 |
| `mamba-2.8b-decode-b64-bfloat16` | A 5120×16 float32 · B_in 64×1×16×1 bfloat16 · C_in 64×1×16×1 bfloat16 · D_in 5120 float32 · delta 64×5120×1 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 64×5120×16 float32 · initial_states 64×5120×16 float32 · u 64×5120×1 bfloat16 · y 64×5120×1 bfloat16 · z 64×5120×1 bfloat16 | 0.003906 | opentile | 51.599 | 54.431% | -35.569 |
| `mamba-2.8b-decode-bfloat16` | A 5120×16 float32 · B_in 1×1×16×1 bfloat16 · C_in 1×1×16×1 bfloat16 · D_in 5120 float32 · delta 1×5120×1 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · initial_states 1×5120×16 float32 · u 1×5120×1 bfloat16 · y 1×5120×1 bfloat16 · z 1×5120×1 bfloat16 | 1.907e-06 | opentile | 4.232 | 15.729% | -74.271 |
| `mamba-2.8b-packed-bfloat16` | A 5120×16 float32 · B_in 1×1×16×4096 bfloat16 · C_in 1×1×16×4096 bfloat16 · D_in 5120 float32 · delta 1×5120×4096 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · seq_idx 1×4096 int32 · u 1×5120×4096 bfloat16 · y 1×5120×4096 bfloat16 · z 1×5120×4096 bfloat16 | 0.03125 | opentile | 1995.276 | 5.286% | -84.714 |
| `mamba-2.8b-prefill-bfloat16` | A 5120×16 float32 · B_in 1×1×16×4096 bfloat16 · C_in 1×1×16×4096 bfloat16 · D_in 5120 float32 · delta 1×5120×4096 bfloat16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · u 1×5120×4096 bfloat16 · y 1×5120×4096 bfloat16 · z 1×5120×4096 bfloat16 | 0.03125 | opentile | 1941.968 | 5.430% | -84.570 |
| `mamba-2.8b-prefill-float16` | A 5120×16 float32 · B_in 1×1×16×4096 float16 · C_in 1×1×16×4096 float16 · D_in 5120 float32 · delta 1×5120×4096 float16 · delta_bias 5120 float32 · delta_softplus=True · final_states 1×5120×16 float32 · u 1×5120×4096 float16 · y 1×5120×4096 float16 · z 1×5120×4096 float16 | 0.007812 | opentile | 1915.350 | 5.506% | -84.494 |

## 提交者的分析与经验

### SelectiveScanFwdOp · OpenTileIR 优化经验（2026-12-30 路线切换）

> 路线：OpenTileIR（Triton-Ascend 3.6.0 + OpenTileAS/OpenTileConverter，
> `/home/l00970450/ot-950-dev`）。按用户指令「未达标算子都切 OpenTileIR」，
> 2026-12-30 从 AscendNPU-IR（18.8954%）切换而来；原包完整备份在
> `runs/backup-selscan-ir-20261230/`，可整目录回退；试点目录归档在
> `runs/ot-selscan-candidate_ot-20261230/`。本轮只做路线切换与登记，未重新
> 投卡测量（数据来自已有单轮 `runs/ot-selscan-measure9-20261230b`，卡 6）。

### 优化原理

`SelectiveScanFwdOp` 是 Mamba-1 S6 前向（manifest `mamba.yaml`，
`workloads.mamba.selective_scan_ref`）：

```
dt[d,t] = softplus(delta[d,t] + delta_bias[d])          # 或 delta + bias
h[t,d,n] = exp(dt[d,t]*A[d,n]) * h[t-1,d,n]
           + (dt[d,t]*u[d,t]) * B_in[g,n,t]
y[d,t] = (sum_n C_in[g,n,t]*h[t,d,n] + D_in[d]*u[d,t]) * silu(z[d,t])
g = d // (D/G)
```

`h` 从 `initial_states` 或 0 开始；`seq_idx` 与前一个 token 不同时在该步前清零；
`final_states` 是最后一步后的 `h`。输入 `u,delta,z [B,D,T]`、`A [D,N]` fp32、
`B_in,C_in [B,G,N,T]`、`D_in,delta_bias [D]`、`seq_idx [B,T]` int32、
`initial_states [B,D,N]` fp32；输出 `y [B,D,T]`（输入 dtype，bf16/fp16/fp32）与
`final_states [B,D,N]` fp32。全 fp32 计算、`y` 最后舍入一次；容差 `Exact`：bf16
1.6e-2、fp16 1e-3、fp32 1e-5（逐输出按 dtype）。官方 9 例覆盖 bare/grouped/
prefill/packed/decode，`N∈{16,32}`、`G∈{1,8}`。

候选（`candidate/selective_scan.py`）是单 kernel：

- **状态朝向**：一个 program 处理 `(b, 通道块)`，块内 `DB` 个通道属于同一 group；
  状态 tile `[N, DB]` fp32。最后一维 `DB`（64-lane 向量方向）是向量 lane，
  `N` 是行循环。状态更新是 `N` 次整宽向量指令、readout `sum_n` 是 `N` 次整宽
  `vadd`。相反朝向 `[DB,N]` 会被后端降成“每通道一个 padding 到 64-lane 的向量、
  循环 DB 次”（readout 是 64 次 16-lane `vcadd`），实测慢 1.5–2×。
- **per-token 读**：`u/delta/z` 每 token 读连续 `[DB]` 向量；`T>1` 时 wrapper 先做
  `[B,D,T]→[B,T,D]` contiguous 拷贝、`B/C` 做 `[B,G,N,T]→[B,G,T,N]` 小拷贝；
  `T==1` 两种布局地址相同，decode 走零拷贝路径。`y` 两种路径都直接写官方
  `[B,D,T]`。
- **状态张量**：`A/initial_states/final_states` 按连续 `[DB,N]` 行读/写，再每
  program 一次 `tl.trans` 成 `[N,DB]`（HBM 访问不变）。
- **DB 启发式**：`DB=256`（`N≤16`）或 128（`N>16`）起，取能整除 `D` 且仍留下
  `B*D/DB ≥ 24` 个 program 的最大 2 的幂。官方 9 例实际：`bare-scan-bfloat16`
  与 `mamba-2.8b-decode-b64-bfloat16`→256，2.8b/1.4b/`grouped-state-bfloat16`/
  `mamba-2.8b-packed-bfloat16`→128，`mamba-130m-no-gate-float32`→64。依据：
  VF 内层循环一次处理 `DB/64` 个向量，DB 越大每元素标量开销越低；但 program
  太少掉并行度（`bare-scan-bfloat16` 256 比 128 快 1.4×、`mamba-2.8b-prefill-bfloat16`
  128 比 256 快 1.4×）。
- **softplus/silu**：`where(x>20, x, log(1+exp(x)))`（与 IR 同式）；`z/(1+exp(-z))`；
  读入 bf16/fp16 先转 fp32；`exp` 走硬件 `vexp`。
- **后端行为（根因）**：`[N,DB]` 下每 token 仍被 outline 成 **7 个 VF**（u/delta/z
  转换、softplus、状态更新、readout 归约、silu gate 等），VF 间走
  `mov.out.to.ub / mov.ub.to.out` 与 `wait_flag/set_flag`（每 token 共 29 个
  set/wait flag）；状态更新 VF 是 `N` 次标量循环。对比 IR v4js 的每 token 单
  SimdVF 15 条向量指令 + 128-token `T.copy` 窗口 + 2-token 预取，这是 0.61× 的
  主因。`PipeUtilization`（首版 `[DB,N]`，bare）显示 `aiv_vec_ratio=0.995`、
  `aiv_mte2=0.623`、`aiv_scalar=0.163` ⇒ 向量发射受限，转置只占约 6%。
- **极端例**：`mamba-130m-no-gate-float32`（`B=1,D=1536`）只有 24 个 program
  （56 核用 43%）；DB=128 向量效率约 3× 但只剩 12 个 program（更慢）。并行度与
  向量效率硬冲突；IR 的 4-ch/block 网格有 384 个 block 能吃满核。

### 实测结果

**正确性**：官方 `benchmarks.ascend.runner.benchmark_case` →
`workloads.numerics.verify`，官方 seed/输入/参考/容差，**9/9 verify 通过**
（`runs/ot-selscan-verify9-final-20261230`，`passed=9 failed=0
source_changed=false`；每例 `y`、`final_states` 2/2 输出，`preserve_inputs`
通过）。`max_abs_err` 与 IR 前提交逐例相同：`bare-scan-bfloat16`
0.00390625、`grouped-state-bfloat16`/`mamba-1.4b-prefill-bfloat16`/
`mamba-2.8b-prefill-bfloat16`/`mamba-2.8b-packed-bfloat16` 0.03125、
`mamba-2.8b-prefill-float16` 0.0078125、`mamba-2.8b-decode-bfloat16`
1.907e-6、`mamba-2.8b-decode-b64-bfloat16` 0.00390625、
`mamba-130m-no-gate-float32` 1.0133e-5。无参考桩、无容差放宽、共享 tree 未改。

**性能（3/15/1GiB，`development-only-unlocked`，卡 6）**：`tools-selscan/
measure_opentile.py`（`tools-gla` 原样副本，只换 `--op`）复用官方
`ProfilerTimer`（WARMUP=3、REPEATS=15、1 GiB flush、`mean_device_busy_union_ms`）；
`--no-baseline`（只测注入的 `opentile` factory）；站点 guard 旁路、无锁频。
**提交采用单一整轮** `runs/ot-selscan-measure9-20261230b`（9 例全 measured，
15 样本全保留；9 例均无 >1.5× 中位离群，最大/中位 1.20× 是
`mamba-2.8b-prefill-bfloat16` 的一个 2.303 ms 样本；该轮 host load average
130.01–163.88）。

| case | OT µs | OT MBU | IR µs | IR MBU | OT/IR |
|---|---:|---:|---:|---:|---:|
| mamba-2.8b-decode-b64-bfloat16 | 51.60 | 54.43% | 28.49 | 98.60% | 0.55× |
| mamba-2.8b-decode-bfloat16 | 4.23 | 15.73% | 5.02 | 13.27% | **1.19×** |
| mamba-130m-no-gate-float32 | 2041.58 | 2.33% | 404.43 | 11.78% | 0.20× |
| bare-scan-bfloat16 | 712.29 | 5.97% | 432.28 | 9.84% | 0.61× |
| mamba-2.8b-prefill-bfloat16 | 1941.97 | 5.43% | 1239.11 | 8.51% | 0.64× |
| mamba-1.4b-prefill-bfloat16 | 1937.23 | 4.36% | 994.86 | 8.48% | 0.51× |
| mamba-2.8b-prefill-float16 | 1915.35 | 5.51% | 1242.65 | 8.49% | 0.65× |
| mamba-2.8b-packed-bfloat16 | 1995.28 | 5.29% | 1680.57 | 6.28% | 0.84× |
| grouped-state-bfloat16 | 6383.80 | 5.47% | 7238.54 | 4.82% | **1.13×** |
| **等权均值** | | **11.6120%** | | **18.8954%** | **0.614×** |

- 路线切换代价：**约 −7.3pp MBU（18.90→11.61）**；逐例 MBU 比值均值 0.70×。
  `mamba-2.8b-decode-bfloat16` 与 `grouped-state-bfloat16` 两例快于 IR，其余
  0.20–0.84×。
- 开发历史（保留、不采用）：`runs/ot-selscan-measure9-20261230a` 是首版 `[DB,N]`
  实现（不同代码），均值 6.6635%；改成 `[N,DB]`+`tl.trans` 状态+DB 启发式后到
  11.6120%（1.74×）。`runs/ot-selscan-measure9-20261230c` 为污染轮
  （`mamba-2.8b-decode-bfloat16` 1.262 ms、`mamba-2.8b-decode-b64-bfloat16`
  0.541 ms、`mamba-1.4b-prefill-bfloat16` 5.632 ms；其余 6 例与 b 一致），由
  容器外进程 `scratch-ot-gqapaged/dbg13.py` 引起，保留不采用。
- 消融与负结果（`candidate/README.md`、`scratch-ot-selscan/`）：`loop_unroll_factor`
  2/4 更慢；`num_stages=2` 方向不一致；`num_warps` 无差别；手写 2-token 掩码预取
  慢 6×；token 分块+`extract_slice/insert_slice` 编译失败（vf stack 553408>6144）
  或慢 3×；DB 扫参给出当前启发式。

### 局限与回退

- **覆盖**：只官方 9 例形状/dtype/flags（含 `mamba-2.8b-packed-bfloat16` 的
  seq_idx、decode 的 `initial_states`、`grouped-state-bfloat16` 的 G=8/N=32）；
  `N` 须为 2 的幂且 ≤128、`DB` 须整除 `D/G`，否则抛 `NotImplementedError`；
  无通用 masked fallback，非官方形状未验证。
- **精度**：全 fp32 计算，bf16/fp16 `y` 误差与 IR 前提交逐例相同；
  `mamba-130m-no-gate-float32` 的 max_abs_err 1.0133e-5（IR 9.95e-6）贴 1e-5 容差
  上限；一个非官方形状的合成 `initial_states` 例曾单点 2.1e-5 相对超差，精度
  余量有限。
- **测量**：`development-only-unlocked`、guard 旁路、`--no-baseline`；无独占
  窗口，host load 130–164；`runs/ot-selscan-measure9-20261230c` 三例被外部进程
  污染（已保留不采用）；采用值来自干净轮 `runs/ot-selscan-measure9-20261230b`。
  正式验收/锁频复测仍待补。
- **最差例**：`mamba-130m-no-gate-float32` 0.20×（24 program，并行度不足）；
  其次 `mamba-1.4b-prefill-bfloat16` 0.51×、`mamba-2.8b-decode-b64-bfloat16`
  0.55×。
- **回退**：恢复 `runs/backup-selscan-ir-20261230/` 的 `candidate/`、
  `results.jsonl`、`environment.json`、`submission.json`、`experience.md` 到
  `operators/SelectiveScanFwdOp/submission/`，再在 fork `scripts/stages` 临时树
  重跑 `check.py SelectiveScanFwdOp --seal` 即回到 AscendNPU-IR 路线（18.8954%）。
- **试点历史**：原 `candidate_ot/` 归档在 `runs/ot-selscan-candidate_ot-20261230/`；
  更详细的试验、生成码和剖面证据在 note
  `note-about/2026-12-30-2245-OpenTileIR-SelectiveScan-试点-candidate_ot-9of9verify-均值MBU11.61-IR0.61x.md`。

### 下一步

1. **干净/锁频窗口重测 9 例**（最好 `locked-v1`），确认 11.612% 与单轮
   `results.jsonl`；现在只有 measure b 一轮干净。
2. **低并行例**：`mamba-130m-no-gate-float32`（0.20×，24 program）与
   `mamba-1.4b-prefill-bfloat16`：N 维拆 2–4 个 program + fp32 `y` 部分和
   workspace + 二次归约 kernel，预估 130m 2.3→~6%、1.4b 4.4→~7%（额外约 100 MB
   流量，需实测）。
3. **减少每 token 的 VF/同步**：把 u/delta/z 转换与 softplus 融进状态更新 VF
   （合并表达式/index 计算，观察后端融合组），试 `disable_licm`/不同 ns 组合；
   目前看代码层控制口有限。
4. **通用性**：补 masked fallback（非 2 幂 N / 任意 D）、fp16/fp32 官方兼容、
   非官方 shape 的 pytest/`tests/ops/test_selective_scan.py`。
5. **路线**：当前按用户指令保持 OpenTileIR；若需回到 AscendNPU-IR，按上面
   「回退」恢复备份即可（18.8954%）。
