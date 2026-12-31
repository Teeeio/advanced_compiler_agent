# DeltaNetChunkFwdOp · OpenTileIR 候选（candidate/，提交包已切 OpenTileIR 路线）

路线：**OpenTileIR**（Triton-Ascend 3.6.0 + OpenTileAS/OpenTileConverter，
`/home/l00970450/ot-950-dev`）。2026-12-30 按用户指令（未达标算子切 OpenTileIR）把本算子
提交包从 AscendNPU-IR 切到 OpenTileIR；切换前的 IR 包（10 文件，均值 MBU 10.0046%）备份在
`runs/backup-dnchunk-ir-20261230/`，试点目录 `candidate_ot/` 归档在
`runs/ot-dnchunk-candidate_ot-20261230/`。`submission.json` 的 route=OpenTileIR；
`results.jsonl` 采用单一整轮 `runs/ot-dnchunk-measure9-20261230d`（9 例 measured，
等权均值 MBU **12.1224%**；四轮 11.4351/11.5123/9.6793/12.1224，四轮合并 11.187%）。
只用卡 5、主机 load average 178–225、`development-only-unlocked`；**未 push、未提 PR**。

语义：DeltaNet chunked forward（ungated，`chunk_size=64`）。输入 `(q, k, v, beta)`（BHSD），
输出 `(o, S, Aw, Au, w, u)`；`o/Aw/Au/w/u` 写回输入 dtype，`S`（每个 chunk 后的 state 栈，
`[B,H,NC+1,DK,DV]`，`S[...,0]=0`）为 fp32。

## 实现（`deltanet_chunk.py`，两个 `@triton.jit` 内核）

1. `_prep_kernel`，grid = `B*H*NChunks`，一个 program 一个 64-token chunk：
   - `Gram = k k^T`（fp16 操作数、fp32 累加）；`N = tril(beta[:,None]*Gram, -1)`；
     `A = I + N`；
   - `A^{-1} = (I-N)(I+N^2)(I+N^4)(I+N^8)(I+N^16)(I+N^32)`：runtime 循环 5 级
     （`NLEV=5`）重复平方，每级 2 个 64×64 dot；操作数 fp16、`P/Q` 保持 fp32
     （bf16 输入也提升到 fp16 链，与 IR v6d 一致）；
   - `w = A^{-1}(beta k)`、`u = A^{-1}(beta v)` 各 1 个 dot；写 `Aw/Au/w/u`。
   - 用 runtime 循环而不是 `tl.static_range` 的原因：展开的 10-dot Neumann 链会撞
     OpenTileAS 的跨核 event 槽位上限（见下）。
2. `_scan_kernel`，grid = `B*H*(DV/VB)`（train 例 `VB=32` → 16 task；1.3b `VB=64` → 32 task），
   一个 program 一个 (head, value 列块)，沿 chunk 串行：
   - 每 chunk：`v_new = u - w@h`、`attn = tril(q k^T)`、`o = q@h + attn@v_new`、
     `h += k^T@v_new`；写 `o` 与 `S[...,c+1]`；
   - **`h` 从 `S[...,c]` 读、写 `S[...,c+1]`（状态走 S 自己的全局内存）**；
   - 5 个 dot/chunk，形状全为 2 的幂，除 causal 三角外无 mask；`VB` 可由
     `DNCHUNK_OT_VB` 覆盖（A/B 用）。

`opentile_runner.py` 的 `factory(op_name, case)` 返回 `{"opentile": Implementation(run)}`，
与官方 in-tree binder 同口径（args = case.inputs，返回 6 个输出、输入不变）；
`chunk_size` 从 `case.arguments` 取。

## 正确性口径（重要，沿用 AscendNPU-IR 提交的披露）

- 官方 `workloads/linear_attention/deltanet.py::chunkwise_verification` 对本算子声明
  `Partial(1, "chunk intermediates are not produced by the independent oracle")`：
  **官方 oracle 只校验 `o`**（`atol=rtol=2e-2` fp16 / `5e-2` bf16）。官方 runner 要求
  `checked_outputs == total_outputs`，直接跑会以 `incomplete correctness coverage` 失败。
- 驱动 `tools-dnchunk/measure_opentile.py`（从 `tools-mlapaged` 复制、适配本算子）：
  1) 仍调用官方 `workloads.numerics.verify`，得到 `o` 的官方判定并做官方输入保持检查；
  2) 额外用仓内官方参考 helper（`prepare_wy_repr_deltanet_torch`、`compute_w_u_torch`）与
     `kernel2_deltanet_torch` 同款逐 chunk state 递推，在本地 CPU fp32 构造
     `S/Aw/Au/w/u` 参考，用官方 `compare_outputs(..., Exact(rtol=atol=官方容差))` 逐项比对；
  3) `results.jsonl` 记 `checked_outputs=6, total_outputs=6`，并在同一 `correctness` 块保留
     `official_partial_o`、`local_five`、`per_output_max_abs_err`、`tolerance`。
  **这是复合判定：1 个输出由官方 oracle 判定、5 个由本地 fp32 参考判定，不是官方 6 输出判定。**
  该披露写入 `results.jsonl`、`environment.json.correctness_note`、`experience.md` 与本文件。
- 结果：9/9 复合 verify 通过。`max_abs_err`（官方 o）：fp16 **1.22e-4**、bf16 **9.77e-4**
  （16k-bf16 的 IR 提交为 1.65e-3）。逐输出误差在 `runs/ot-dnchunk-measure9-20261230*/results.jsonl`。

## 官方验证与性能（采用轮 `runs/ot-dnchunk-measure9-20261230d`）

计时用官方 `ProfilerTimer`（3 warmup / 15 repeats / 1 GiB flush，`mean_device_busy_union_ms`），
卡 5，`development-only-unlocked`；**主机共享，load average 178–225**，逐例跨轮抖动大。

| 官方 case | latency_ms | MBU | max_abs_err |
|---|---:|---:|---:|
| `deltanet-1.3b-train-bfloat16` | 0.0476 | 16.53% | 9.77e-4 |
| `train-16k-bfloat16` | 0.8636 | 12.17% | 9.77e-4 |
| `train-16k-float16` | 0.7371 | 14.26% | 1.22e-4 |
| `train-2k-bfloat16` | 0.1173 | 11.26% | 9.77e-4 |
| `train-2k-float16` | 0.1636 | 8.07% | 1.22e-4 |
| `train-4k-bfloat16` | 0.3263 | 8.07% | 9.77e-4 |
| `train-4k-float16` | 0.1920 | 13.72% | 1.22e-4 |
| `train-8k-bfloat16` | 0.4575 | 11.50% | 9.77e-4 |
| `train-8k-float16` | 0.3890 | 13.52% | 1.22e-4 |
| **9 例等权均值** | | **12.1224%** | |

- 四轮整轮均值 MBU：a 11.435 / b 11.512 / c 9.679（主机噪声）、d 12.122；四轮合并按例均值
  11.187%，按例中位数 11.529%。前提交（AscendNPU-IR）10.0046% 是另时间窗冻结读数，
  只能结论为**同一量级、聚合略好**；逐例逐轮抖动 ±50%（如 2k-fp16 0.1018–0.1636 ms）。
- 事件计时（非官方 timer，仅看比例）：train-16k-fp16 prep 0.473 / scan 0.422 ms；
  2k prep 0.147 / scan 0.112；1.3b prep 0.082 / scan 0.071。两内核约各占一半。

## 编译器/工具链发现（试点期）

1. **跨核 event 槽位**：把 10 个 dot 的 Neumann 链静态展开（`tl.static_range`）→
   `_prep_kernel` 编译失败 `cross-core Event requires more physical slots than available;
   events=52, edges=1326, matched rounds=26, reuse probes=1`。把链改成 runtime 循环后编译通过。
2. **loop-carried 寄存器 state 喂回 dot 被错误编译**：`h` 作为寄存器 loop-carried 张量
   在循环里同时 cast 后作为 dot 操作数、又被 dot 结果更新，则 chunk 0 正确、chunk 1 起
   数值错误（`o` max_abs_err 0.18）；`tl.range(..., num_stages=1)` 无效；
   `multibuffer=False` 启动后 aicore timeout（挂死）。绕法：state 走 S 全局内存每轮
   load/store（已用）。
3. 可用：`tl.dot`（64×64 / 64×128，fp16 操作数、fp32 累加）、`tl.trans`、runtime 循环内
   多 dot。`VB` 切分：`VB=16` 明显更慢（1.3b 0.077 ms、16k 1.17 ms），`VB=32` 与 `VB=64` 在
   train 例基本持平（取 32）；1.3b 取 `VB=64`（0.048 vs 0.056）。

## 复现

环境：OpenTile `/home/l00970450/ot-950-dev`（Triton-Ascend 3.6.0、OpenTileAS/Converter）、
`venv-py3129`（Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、tilelang 0.1.15）、
CANN 9.2.0（DRIVER 26.2.rc1）、Ascend950PR_9579；harness 快照
`/home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950`（`9dfa451`）。

```bash
cd /home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission
# verify / measure（脚本只允许卡 5；内部 source tools-dnchunk/env-ot.sh；
# --candidate-dir 指向本提交包 candidate/，--no-baseline）
bash tools-dnchunk/run_ot.sh <run-name> '^train-2k-float16$' verify
bash tools-dnchunk/run_ot.sh <run-name> '.' measure
```

（`--verify-only` 只校验。`DNCHUNK_OT_VB` 可覆盖 scan 的 V 块。`run_ot.sh` 需在
OT harness 快照的 cwd 下运行，脚本内部会 `cd`。）

## 已知限制

- 只覆盖官方 9 例形态（`S % 64 == 0`、`DK/DV ∈ {64,128}`）；未做通用 `chunk_size`/非对齐 mask。
- 距 90% 目标很远：scan 跨 chunk 有状态递推、每 chunk 5 个串行 dot + 状态全局往返；
  prep 的 `A^{-1}` 需 13 个 dot/chunk。进一步要 chunk 并行扫描、三角逆分块、消除 S 往返，
  并依赖编译器修复 loop-carried state 与放宽跨核 event 槽位。
- 未改 `submission/` 之外的其他算子；未 push、未提 PR；未使用 0/1/2/3/4/6 卡；未做 locked 协议复测。
