# CausalConv1dUpdateFwdOp · OpenTileIR/Triton 候选（route=OpenTileIR）

本目录是本算子的 **OpenTileIR** 路线实现（替换原 AscendNPU-IR 记录）。实现为一个
`@triton.jit` 内核 + 运行时选块，文件：

| 文件 | 作用 |
|---|---|
| `causal_conv1d_update.py` | Triton/OpenTile 内核与 `causal_conv1d_update(x, weight, conv_state, bias=None)` 入口 |
| `opentile_runner.py` | `factory(op_name, case)` 适配器：对唯一 mutated 输入 `conv_state` 做私有 copy + 每轮 reset，返回 `(output, state_copy)` |
| `README.md` | 本说明 |

## 算子与实现

一个解码步的因果 depthwise 卷积（W=4、SiLU）：

```
output[b,d] = SiLU(bias[d] + Σ_{k<3} weight[d,k]*conv_state[b,d,k] + weight[d,3]*x[b,d])
conv_state[b,d,:] ← (conv_state[b,d,1], conv_state[b,d,2], x[b,d])
```

fp32 累加、输出一次舍入回输入 dtype，state 中保留的 token 逐 bit 不变。官方 4 例均为
W=4 / SiLU，B∈{1,64,256}、D∈{5376,8192}、bf16/fp16，`bias` 可选。

内核（`_causal_conv1d_update_kernel`，grid = `B * (D // C)`）：

1. `conv_state` 以稠密 2D tile `[C,3]` 读入（每行 3 个连续 tap），随即 `tl.trans` 成
   `[3,C]`；三个 tap 成为连续**行**，用 Ascend 扩展 `extract_slice` 取行（免费视图）。
2. `weight` 以 `[C,4]` 读入，`tl.trans` 成 `[4,C]`，同样取 4 行 w0..w3。
3. 全部算术语义在连续 `[C]` 向量上（fp32 累加、`acc*sigmoid(acc)`、一次舍入），写 `output`。
4. 新 state `(s1,s2,x)` 先拼成 `[3,C]`，`tl.trans` 回 `[C,3]` 原地写回。

`C` 运行时按 D 的因子选择（优先 128 的倍数，`B*(D//C) >= 32`，上限 1536）：
官方 4 例为 b1→128、b64/b256→1344（D=5376）、qwen3→1024（D=8192）。
D 没有候选因子时回退到带 mask 的 1D stride-3 内核（正确、慢）。

### 布局约束（为什么是这套写法）

`conv_state` 的 `[B,D,3]` 是每通道 3 个连续元素（行距 6 B，非 32 B 对齐）。在本
OpenTile 版本上：

- 1D stride-3 load/store 被标量 gather（v1 候选，0.333% MBU）；
- 把 `[C,3]` reshape 成 `[G,16,3]` 会把形状推回 vload/vstore，触发
  `require_aligned_rows` row-pad 冲突（`cannot row-pad this storage group without a
  layout conversion`）；`tl.trans` 是能阻断该形状传播的算子；
- `[C,3]` 稠密 tile + `trans` + `extract_slice` 是当前能合法且高速取到 3 个 tap 的路径；
- 写回仍走 row-padded `[C,3]` vstore：3 宽行被补到 16（5.33×），是当前唯一瓶颈
  （见下）。`extract_slice` 带 stride、masked 周期 vstore、stride-3 `insert_slice`、
  `trans`+`reshape` 后 store 均不可用或更慢。

## 官方验证（4/4）

`benchmarks.ascend.runner.benchmark_case`，官方 seed / 输入 / reference，检查
`output` 与 `conv_state` 两个输出：

| case_id | dtype | max_abs_err | 官方容差 |
|---|---|---:|---:|
| `mamba2-2.7b-decode-b1-bfloat16` | bf16 | 0.0 | 1.6e-2 |
| `mamba2-2.7b-decode-b64-bfloat16` | bf16 | 0.001953125 | 1.6e-2 |
| `mamba2-2.7b-decode-b256-bfloat16` | bf16 | 0.00390625 | 1.6e-2 |
| `qwen3-next-decode-b64-float16` | fp16 | 0.000244140625 | 1e-3 |

## 性能（官方口径 3/15/1GiB，`development-only-unlocked`）

| case_id | 本候选 µs | 本候选 MBU | 原 AscendNPU-IR MBU |
|---|---:|---:|---:|
| `mamba2-2.7b-decode-b1-bfloat16` | 3.153 | 2.770% | 3.719% |
| `mamba2-2.7b-decode-b64-bfloat16` | 51.333 | 6.768% | 68.076% |
| `mamba2-2.7b-decode-b256-bfloat16` | 172.356 | 8.004% | 95.320% |
| `qwen3-next-decode-b64-float16` | 63.898 | 8.269% | 78.029% |
| **4 例等权均值** | | **6.453%** | **61.286%** |

- **这是明确的退步**：路线切换后 4 例均值从 61.286% 降到 6.453%（约 9.5×），
  目标 90%。以当前证据按 S3 交接，不满足 S4。
- 分解（b64）：读 state + 取 3 tap + 读 weight + SiLU + 写 output 共约 **6.0µs**；
  写回新 state 约 **30–35µs**。写回慢的原因：row-pad 把 3 宽行补到 16（5.33×），
  VF 产出经 row-padded `[C,3]` 布局写回只有约 60 GB/s 有用带宽。对照：`[C,3]`
  纯 DMA copy 9.0µs、`[C,3]` load+bf16 add+store 29.9µs、`[G,48]`（无 padding）
  load+add+store 5.7µs（不能用 2 的幂次 split/interleave 构造 3 交错）。
- 计时协议：3 warmup / 15 repeats / 1 GiB flush、device busy union 均值、峰值
  1.6e12；卡未锁频，`development-only-unlocked`（不是 `ascend950-profiler-locked-v1`）。
  `results.jsonl` 保留 15 个样本与逐样本记录。

## 复现

在仓库根目录（OpenTile 环境见 `docs/guides/opentile.md`，先 `bash scripts/setup/opentile/ot.sh check`）：

```bash
candidate=operators/CausalConv1dUpdateFwdOp/submission/candidate
python -B scripts/stages/check.py CausalConv1dUpdateFwdOp --seal      # 指纹 + 静态自检
python -B scripts/stages/check.py CausalConv1dUpdateFwdOp --preview   # 逐例报告
```

运行官方 verify / ProfilerTimer 计时（本候选的测量入口）：

```bash
ot=scripts/setup/opentile/ot.sh
PYTHONPATH="$candidate:$PWD:$PWD/src" bash "$ot" run \
  python -B scripts/benchmark_ascend.py --op CausalConv1dUpdateFwdOp \
  --implementation-factory opentile_runner:factory --cases <case_id> ...
```

本候选的 `opentile_runner.py` 与 `benchmarks.api.Implementation` 的
`factory -> {"opentile": Implementation(run=..., args=..., reset=...)}` 契约一致；
`conv_state` 是唯一 mutated 输入，私有 copy 在计时窗口外 reset。只支持 W=4 / SiLU；
`conv_state` 需连续；未对齐 D 走 1D stride-3 回退。

## 局限与回退

- 4 例均值 6.453%，远低于 AscendNPU-IR 的 61.286%；瓶颈是 `conv_state` 写回
  （`[C,3]` row-padded vstore）。当前不以 S4 提交。
- 回退：D 没有候选因子（16 的倍数等）时走 1D stride-3 内核，正确但慢。
- 上游需求：`[C,3]` 紧凑 vstore 或 `tl.reshape` 形状传播开关；修好
  `compile_mode="simt"` 的 stride≠1 访问与 f32→bf16 转换后可改纯 SIMT VF 路线。
