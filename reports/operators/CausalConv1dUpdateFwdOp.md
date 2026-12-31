# CausalConv1dUpdateFwdOp

[项目进度](../README.md) · [提交材料 949a3e15](https://github.com/Teeeio/advanced_compiler_agent/tree/949a3e151343edb78c22e0ae74f3dfb7ac778a75/operators/CausalConv1dUpdateFwdOp/submission) · 2026-12-31

[![CausalConv1dUpdateFwdOp · MBU 与用例覆盖](../versions/CausalConv1dUpdateFwdOp/949a3e151343edb78c22e0ae74f3dfb7ac778a75.svg)](../versions/CausalConv1dUpdateFwdOp/949a3e151343edb78c22e0ae74f3dfb7ac778a75.svg)

**自动摘录**　本轮　OpenTileIR/Triton 路线切换（替换 AscendNPU-IR 61.286% 记录… · 下一步　1) 写回是唯一瓶颈：等 OpenTileAS 提供 [C,3] 紧凑 vstore（或 reshape…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 fanfangfei · OpenTileIR

**本轮验证**　共 4 例，正确性通过 4 例。

**平均 MBU 6.453%**，距 90% 目标还差 83.547 个百分点。

已测 4 例中，0 例的 MBU 达到 90%。最低的两例依次为 `mamba2-2.7b-decode-b1-bfloat16`（2.770%）、`mamba2-2.7b-decode-b64-bfloat16`（6.768%）。

**下一步**　1) 写回是唯一瓶颈：等 OpenTileAS 提供 [C,3] 紧凑 vstore（或 reshape 形状传播开关）后重测；2) 若 compile_mode=simt 修好 stride≠1 与 f32→bf16 cvt，改纯 SIMT VF 路线（对照 IR 68–95%）；3) 保持 S3，4 例均值 ≥90 才考虑 S4；4) D 无候选因子回退 1D stride-3；5) 是否回退 IR 路线由 lead/用户定（61.286% → 6.453%）。

**提交说明**　OpenTileIR/Triton 路线切换（替换 AscendNPU-IR 61.286% 记录，明显退步）：conv_state[B,D,3] 用 [C,3] 稠密 2D tile + tl.trans + extract_slice 取 3 tap，fp32 累加、SiLU、一次舍入；C 按 D 因子选。官方 4/4 Verify 通过（output+conv_state），3/15/1GiB 均值 MBU 6.453%（IR 61.286%，差 9.5×）：b1 2.770%、b64 6.768%、b256 8.004%、qwen3 8.269%。瓶颈=新 state 写回：[C,3] row-pad 到 16（5.33×），写回 30–35µs，读+算仅 ~6µs。上游需求：[C,3] 紧凑 vstore 或 SIMT stride≠1 修复。

[本路线历史最佳 6.453%](https://github.com/Teeeio/advanced_compiler_agent/commit/949a3e151343edb78c22e0ae74f3dfb7ac778a75)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 4/4 · MBU 6.453%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-2.7b-decode-b1-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 1×5376×3 bfloat16 · output 1×5376 bfloat16 · weight 5376×4 bfloat16 · x 1×5376 bfloat16 | 0 | opentile | 3.153 | 2.770% | -87.230 |
| `mamba2-2.7b-decode-b256-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 256×5376×3 bfloat16 · output 256×5376 bfloat16 · weight 5376×4 bfloat16 · x 256×5376 bfloat16 | 0.003906 | opentile | 172.356 | 8.004% | -81.996 |
| `mamba2-2.7b-decode-b64-bfloat16` | activation=silu · bias 5376 bfloat16 · conv_state 64×5376×3 bfloat16 · output 64×5376 bfloat16 · weight 5376×4 bfloat16 · x 64×5376 bfloat16 | 0.001953 | opentile | 51.333 | 6.768% | -83.232 |
| `qwen3-next-decode-b64-float16` | activation=silu · conv_state 64×8192×3 float16 · output 64×8192 float16 · weight 8192×4 float16 · x 64×8192 float16 | 0.0002441 | opentile | 63.898 | 8.269% | -81.731 |

## 提交者的分析与经验

### CausalConv1dUpdateFwdOp 提交记录（S3 optimization，route=OpenTileIR）

- 本轮按用户指令把提交包**切换到 OpenTileIR 路线**（原 AscendNPU-IR 包备份在
  `runs/backup-ccupd-ir-20261230/`，旧成绩 61.286% 保留可回退）。
- 候选：`candidate/` 3 文件（`causal_conv1d_update.py`、`opentile_runner.py`、`README.md`）；
  `candidate_sha256 = 420919683a7f90a511388e98055be943d0db1fb18446cca2eb79f97d489e0e18`。
- 结论：官方 **4/4 Verify** 通过（每例 `output`、`conv_state` 2/2），3/15/1 GiB 4 例等权
  均值 **MBU 6.453%**，仍 < 90 ⇒ **S3 optimization**。**这是明确的退步**：同一提交包从
  AscendNPU-IR 61.286% 降到 6.453%（约 9.5×），差距已如实写入摘要与问题反馈；是否回退
  由用户/维护者决定。

### 优化原理

`CausalConv1dUpdateFwdOp` 是 decode 一步：`x` 为 `(B,D)`、`weight` 为 `(D,4)`、
`conv_state` 为 `(B,D,3)`（唯一 mutated 输入），输出 `y` 并把 state 左移一格写入 `x`
（可选 `bias`、SiLU）。官方 4 例 `declared_bytes` 为 139,776 / 5,558,784 / 22,073,856 /
8,454,144 字节，`flops` 很小，是纯访存算子，看 MBU。

**布局难点**：`conv_state` 每通道 3 个连续元素（行距 6 B，非 32 B 对齐）。本 OpenTile
版本上 1D stride-3 访问被标量 gather（旧候选 0.333%）；把 `[C,3]` reshape 成
`[G,16,3]` 会把形状推回 vload/vstore，触发 `require_aligned_rows` row-pad 冲突
（`cannot row-pad this storage group without a layout conversion`）。`tl.trans` 是能阻断
形状传播的算子。

**本轮实现**（`candidate/causal_conv1d_update.py`，grid `B*(D//C)`）：

1. `conv_state` 以稠密 `[C,3]` 2D tile 读入 → `tl.trans` → `[3,C]`；3 个 tap 成为
   连续**行**，用 Ascend 扩展 `extract_slice` 取行（免费视图）；`weight` 以 `[C,4]`
   读入 → `tl.trans` → `[4,C]`，同样取 w0..w3。
2. 算术全部在连续 `[C]` 向量上完成（fp32 累加、`acc*sigmoid(acc)`、一次舍入回输入 dtype），
   写 `output`。
3. 新 state `(s1,s2,x)` 拼 `[3,C]` → `tl.trans` → `[C,3]` 原地写回。
4. `C` 运行时按 D 的因子选（优先 128 倍数、`B*(D//C)>=32`、上限 1536）：
   b1→128（42 blocks）、b64/b256(D=5376)→1344、qwen3(D=8192)→1024。
5. D 无候选因子时回退带 mask 的 1D stride-3 内核（正确、慢）。不做 bf16 reduce
   （本版本 `tl.sum` 对 bf16 `[C,3]` 结果错，先转 f32 才对）。

**读数**：b64 只做读 state + 取 tap + 读 weight + SiLU + 写 output 约 **6.0µs**；
写回新 state 约 **30–35µs**（总 51.3µs）。写回慢的根因是 row-pad 把 3 宽行补到 16
（5.33×）：VF 产出的值经 row-padded `[C,3]` vstore 只有约 60 GB/s 有用带宽。对照
（b64，2 MB 状态）：`[C,3]` 纯 DMA copy 9.0µs、`[C,3]` load+bf16 add+store 29.9µs、
`[G,48]`（16 通道/行，无 padding）load+add+store 5.7µs，但 3-way interleave 无法用
2 的幂次 `split/interleave` 构造。

**已排除的方案**（均为本机实测）：1D stride-3 store 142µs / load 60µs；
`compile_mode="simt"` 对任何 stride≠1 **算错**、f32→bf16 cvt 令 ccec 崩溃、
`compile_mode="simd_simt"` 无收益；`extract_slice` 带 stride、masked 周期 vstore
（2218µs）、stride-3 `insert_slice`（90µs）、`trans`+`reshape` 后 store
（`rtStreamSynchronize failed 0x7bc9b`）均不可用；两 kernel scratch 转换无收益。

### 实测结果

官方 3/15/1GiB（ProfilerTimer，卡 5，未锁频，`development-only-unlocked`）：

| case_id | dtype | µs | MBU | 原 AscendNPU-IR MBU |
|---|---|---:|---:|---:|
| `mamba2-2.7b-decode-b1-bfloat16` | bf16 | 3.153 | 2.770% | 3.719% |
| `mamba2-2.7b-decode-b64-bfloat16` | bf16 | 51.333 | 6.768% | 68.076% |
| `mamba2-2.7b-decode-b256-bfloat16` | bf16 | 172.356 | 8.004% | 95.320% |
| `qwen3-next-decode-b64-float16` | fp16 | 63.898 | 8.269% | 78.029% |
| **4 例等权均值** | | | **6.453%** | **61.286%** |

- 正确性：4/4 Verify 通过（max_abs_err 0 / 1.953e-3 / 3.906e-3 / 2.441e-4；
  容差 bf16 1.6e-2、fp16 1e-3），`output` 与 `conv_state` 两个输出都检查。
- 同一卡、同一轮的对照（历史测量，不同 run）：OpenTileIR 旧试点 0.333% → 本候选
  6.453%（19.4×）；但相对 AscendNPU-IR 61.286% 是 0.105×（差 9.5×）。**路线切换造成
  的退步没有被任何数据掩盖**。
- 计时协议：3 warmup / 15 repeats / 1 GiB flush、device busy union 均值、峰值 1.6e12；
  卡未锁频（`development-only-unlocked`，非 `ascend950-profiler-locked-v1`）；
  `results.jsonl` 保留 15 个样本与逐样本记录。

### 局限与回退

- 4 例均值 6.453%，远低于 90% 目标和原 AscendNPU-IR 61.286%；**S3 不满足 S4**。
- 唯一主瓶颈是 `conv_state` 写回（`[C,3]` row-padded vstore，约 30–35µs）；不是块大小
  / 调度/launch 问题（C 扫描 256/768/896/1344/1792 = 53/41/41/41.5/129µs；b1 小 C=128
  为 2.70µs）。
- 回退：D 无候选因子走 1D stride-3 内核，正确但慢；`candidate/README.md` 写清 W=4/SiLU
  假设与连续要求。
- 若要回退到 AscendNPU-IR（61.286%）：旧 `candidate/`、`results.jsonl`、
  `environment.json`、`submission.json`、`experience.md` 完整备份在
  `runs/backup-ccupd-ir-20261230/`，恢复即可（本提交不自行回退）。

### 下一步

- 上游需求（按影响排序）：(a) OpenTileAS 为 `[C,3]` 提供紧凑 vstore（或 UB 内无
  row-pad 的 3 交错布局），或给 `tl.reshape` 提供关闭形状传播的开关；(b) 修
  `compile_mode="simt"` 的 stride≠1 地址算错与 f32→bf16 cvt 崩溃，改纯 SIMT VF 路线
  （对照 AscendNPU-IR 的 SimtVF 68–95%）；(c) 修 `bf16 tl.sum` 结果错与
  `trans`+`reshape` 运行时 0x7bc9b。
- 拿到 (a) 或 (b) 后先复测 `mamba2-2.7b-decode-b64-bfloat16`（当前 51.3µs）与
  `mamba2-2.7b-decode-b256-bfloat16`（172.4µs），保留改动的标准是均值 MBU 显著高于
  6.453% 且 4/4 Verify 不回退；若仍低于原 IR 61.286%，由用户/维护者决定最终路线。
- 是否回退或保留 route=OpenTileIR 由 lead 统一决定；本轮不 push、不提 PR。
