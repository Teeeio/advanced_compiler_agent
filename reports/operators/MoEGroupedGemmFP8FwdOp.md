# MoEGroupedGemmFP8FwdOp

[项目进度](../README.md) · [提交材料 83696479](https://github.com/Teeeio/advanced_compiler_agent/tree/83696479c6e6089c3d7cc9234a47c4ba5b6d570f/operators/MoEGroupedGemmFP8FwdOp/submission) · 2026-12-31

[![MoEGroupedGemmFP8FwdOp · MBU 与用例覆盖](../versions/MoEGroupedGemmFP8FwdOp/83696479c6e6089c3d7cc9234a47c4ba5b6d570f.svg)](../versions/MoEGroupedGemmFP8FwdOp/83696479c6e6089c3d7cc9234a47c4ba5b6d570f.svg)

**自动摘录**　本轮　OpenTileIR 路线 S3（Triton 3.6.0+OpenTileAS）：原生 FP8 tl.dot（去… · 下一步　1) 与编译器侧确认 extract_slice UB PlanMemory（totalAligned…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 lvpanhao · OpenTileIR

**本轮验证**　共 14 例，正确性通过 14 例。

**平均 MBU 84.482%**，距 90% 目标还差 5.518 个百分点。

已测 14 例中，3 例的 MBU 达到 90%。最低的两例依次为 `ds-v3-e8-up-masked`（64.973%）、`ds-v3-e8-down-masked`（72.517%）。

**下一步**　1) 与编译器侧确认 extract_slice UB PlanMemory（totalAligned 5.1e5-8.4e5 > 253952）与 permute/l2 cache hint 能力，解锁 e8 的 BN512/BK256 行段与 A 复用以打开 90% 空间；2) qwen-b256-down 真 BK256（1536%256==0）与 ds-b256 单分支 BM8+Split-M；3) qwen-b256-up/b64 用显式 per-core 负载均衡调度。

**提交说明**　OpenTileIR 路线 S3（Triton 3.6.0+OpenTileAS）：原生 FP8 tl.dot（去 fp16 unpack 物化）、persistent 28 核、masked 稀疏跳过、BN512/dual128 结构显式 multibuffer、活跃 expert 紧致重排、qwen-b256-down 动态 BM16。官方 14/14 verify 通过；官方 3/15+1 GiB flush 协议 14 例等权平均 MBU 84.48%（MFU 11.14%，基线 0.47%）；最弱 ds-v3-e8-up-masked 64.97%、qwen3-b256-down 74.77%；目标 90% 未达。

[本路线历史最佳 84.482%](https://github.com/Teeeio/advanced_compiler_agent/commit/83696479c6e6089c3d7cc9234a47c4ba5b6d570f)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3 · 性能已测 6/6 · MBU 82.466%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v3-dec-b256-down` | a 32×256×2048 float8_e4m3fn · a_scale 32×256×16 float32 · b 32×7168×2048 float8_e4m3fn · b_scale 32×56×16 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 32 int32 · output 32×256×7168 bfloat16 | 3.39e+38 | opentile | 343.744 | 86.199% | -3.801 |
| `ds-v3-dec-b256-up` | a 32×256×7168 float8_e4m3fn · a_scale 32×256×56 float32 · b 32×4096×7168 float8_e4m3fn · b_scale 32×32×56 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 32 int32 · output 32×256×4096 bfloat16 | 3.376e+38 | opentile | 680.197 | 86.716% | -3.284 |
| `ds-v3-dec-b64-down` | a 32×64×2048 float8_e4m3fn · a_scale 32×64×16 float32 · b 32×7168×2048 float8_e4m3fn · b_scale 32×56×16 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 32 int32 · output 32×64×7168 bfloat16 | 3.39e+38 | opentile | 287.322 | 89.663% | -0.337 |
| `ds-v3-dec-b64-up` | a 32×64×7168 float8_e4m3fn · a_scale 32×64×56 float32 · b 32×4096×7168 float8_e4m3fn · b_scale 32×32×56 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 32 int32 · output 32×64×4096 bfloat16 | 27.38 | opentile | 543.200 | 94.726% | +4.726 |
| `ds-v3-e8-down-masked` | a 8×128×2048 float8_e4m3fn · a_scale 8×128×16 float32 · b 8×7168×2048 float8_e4m3fn · b_scale 8×56×16 float32 · layout={'masked': {'max_m': 128}} · layout_metadata 8 int32 · output 8×128×7168 bfloat16 | 29.75 | opentile | 112.130 | 72.517% | -17.483 |
| `ds-v3-e8-up-masked` | a 8×128×7168 float8_e4m3fn · a_scale 8×128×56 float32 · b 8×4096×7168 float8_e4m3fn · b_scale 8×32×56 float32 · layout={'masked': {'max_m': 128}} · layout_metadata 8 int32 · output 8×128×4096 bfloat16 | 3.39e+38 | opentile | 237.509 | 64.973% | -25.027 |

### Kimi K2 · 性能已测 4/4 · MBU 90.766%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `kimi-k2-dec-b256-down` | a 48×256×2048 float8_e4m3fn · a_scale 48×256×16 float32 · b 48×7168×2048 float8_e4m3fn · b_scale 48×56×16 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 48 int32 · output 48×256×7168 bfloat16 | 29.12 | opentile | 489.120 | 90.600% | +0.600 |
| `kimi-k2-dec-b256-up` | a 48×256×7168 float8_e4m3fn · a_scale 48×256×56 float32 · b 48×4096×7168 float8_e4m3fn · b_scale 48×32×56 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 48 int32 · output 48×256×4096 bfloat16 | 29.75 | opentile | 951.012 | 92.902% | +2.902 |
| `kimi-k2-dec-b64-down` | a 48×64×2048 float8_e4m3fn · a_scale 48×64×16 float32 · b 48×7168×2048 float8_e4m3fn · b_scale 48×56×16 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 48 int32 · output 48×64×7168 bfloat16 | 3.39e+38 | opentile | 358.052 | 89.893% | -0.107 |
| `kimi-k2-dec-b64-up` | a 48×64×7168 float8_e4m3fn · a_scale 48×64×56 float32 · b 48×4096×7168 float8_e4m3fn · b_scale 48×32×56 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 48 int32 · output 48×64×4096 bfloat16 | 3.376e+38 | opentile | 717.104 | 89.671% | -0.329 |

### Qwen3-235B · 性能已测 4/4 · MBU 81.223%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `qwen3-235b-dec-b256-down` | a 16×256×1536 float8_e4m3fn · a_scale 16×256×12 float32 · b 16×4096×1536 float8_e4m3fn · b_scale 16×32×12 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 16 int32 · output 16×256×4096 bfloat16 | 16.38 | opentile | 86.254 | 74.772% | -15.228 |
| `qwen3-235b-dec-b256-up` | a 16×256×4096 float8_e4m3fn · a_scale 16×256×32 float32 · b 16×3072×4096 float8_e4m3fn · b_scale 16×24×32 float32 · layout={'masked': {'max_m': 256}} · layout_metadata 16 int32 · output 16×256×3072 bfloat16 | 3.363e+38 | opentile | 156.104 | 81.688% | -8.312 |
| `qwen3-235b-dec-b64-down` | a 16×64×1536 float8_e4m3fn · a_scale 16×64×12 float32 · b 16×4096×1536 float8_e4m3fn · b_scale 16×32×12 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 16 int32 · output 16×64×4096 bfloat16 | 3.35e+38 | opentile | 77.439 | 81.769% | -8.231 |
| `qwen3-235b-dec-b64-up` | a 16×64×4096 float8_e4m3fn · a_scale 16×64×32 float32 · b 16×3072×4096 float8_e4m3fn · b_scale 16×24×32 float32 · layout={'masked': {'max_m': 64}} · layout_metadata 16 int32 · output 16×64×3072 bfloat16 | 21.62 | opentile | 145.708 | 86.663% | -3.337 |

## 提交者的分析与经验

### 优化原理

`MoEGroupedGemmFP8FwdOp` 是 masked grouped FP8 GEMM（14 例：12 个 decode + 2 个 e8 prefill；每 expert 有效行仅 0–21 行，B 权重占绝大部分访存，访存受限）。本路线为 Triton DSL + OpenTile 编译器栈（OpenTileIR），主线改动：

1. **原生 FP8 Cube**：用 `tl.dot(a_fp8, tl.trans(b_fp8))` 直接走 950PR 的 FP8 矩阵乘路径（OpenTileAS `mmaf`），删掉基线对整张 `a`/`b` 的 fp16 软件解包（2 次额外 launch + `a`/`b` 物化流量），并在 K 每 128 元素块乘上 `a_scale`/`b_scale` 块缩放，保持语义。
2. **persistent 28 核 + masked 稀疏性**：单 kernel 以 `grid=(28,)` 持久调度，核内读取 `layout_metadata[g]`（每 expert 有效行数，clamp 到 M），`if count > 0` 跳过空 expert，只对有效行写回；避免为 0 行做计算/写回。
3. **按 shape 的 tile / 结构分派**：decode 路径用 `BN=512` 双 256-N 块共享 A（`_moe_fp8_decode_bn512b`，`multibuffer=False`）或 `BN=256` 双 128-N dot（`_moe_fp8_decode_dual128`），`qwen3-235b-dec-b256-down` 增加核内 `count<=16 → BM16` 动态分支；e8 用 `BN=256` 单 dot + `a_scale` 预转置连续读 + 波次均衡映射；`M`/`N`/`K` 非对齐时回退到 masked 32×32 `_expert`。
4. **活跃 expert 紧致重排**：核内 PIPE_S 标量扫描 `Counts[0..E-1]` 得 `active_E`，只把 `active_E * num_n` 个任务平铺到 28 核，消除空 expert 在 N 维任务不整除 28 时的核间负载不均（如 `ds-v3-dec-b64-up`、`kimi-k2-dec-b64-down`）。

### 实测结果

同条件对比（官方协议：预热 3 次 + 15 次独立 profiler 采样，每次前 1 GiB flush，`mean_device_busy_union_ms`；`workloads.numerics.verify` 对每个 case 全部输出校验）：

- 原始基线（TRI `fp8.py::moe`：2 次 fp16 unpack + 32×32 `_expert`）官方 14 例平均 MBU **0.47%**（MFU 0.08%）。
- 本候选官方 14 例平均 MBU **84.48%**（MFU 11.07%），14/14 verify 通过；相对基线约 **181×**。
- 代表用例：`ds-v3-dec-b64-up` 89.17% → **94.22%**（577.1→546.1 µs）；`kimi-k2-dec-b64-down` 85.05% → **90.09%**（378.4→357.3 µs）；`kimi-k2-dec-b256-up` **92.64%**、`kimi-k2-dec-b256-down` 90.91% → **90.55%**（MBU 口径 0.2026→0.1838 ms 级别差异见 `results.jsonl`）；`qwen3-235b-dec-b256-down` 72.52% → **74.77%**（88.9→87.8 µs，核内 BM16 轻路径）；`ds-v3-e8-up-masked` 64.97%、`ds-v3-e8-down-masked` 72.52%。
- 逐例 15 采样、正确性（checked/total outputs、max_abs_err）、MBU/MFU 复算见同目录 `results.jsonl` 与 `environment.json`。

### 局限与回退

- 目标 90% 未达（平均 84.48%，差 5.52pp）。最弱 `ds-v3-e8-up-masked` 64.97%、`ds-v3-e8-down-masked` 72.52%：PMU 实测 `aic_mte2` 91–97%（per-core ~50 GB/s 已近峰值），主要浪费是 `a` 在 BN=256 下按 16/28 个 n-tile 重读（MTE2 实际 308/161 MiB vs 声明 247/130 MB）；试图放大 BN=512 或 BK=256/512 时被 OpenTileAS 的 UB PlanMemory（`totalAligned` 5.1e5–8.4e5 B > UB 253,952 B，`multibuffer=False` 不降低 extract 峰值）挡住，`permute(0,2,1)` / `tl.split` 不支持，`eviction_policy` / `l2_bypass` 属性未落到 OpenTileIR。`qwen3-235b-dec-b256-down` 74.77% 受 K=1536 短流水、128 任务 4.57 波尾波与 128B 行段 MTE2 限制；其 `count≤16` 分支实际为 BM16/BK128（BK256 未实现）。
- 已实测否决并回退：e8 BN=128、e8 BN=512、e8 BK=256/512 extract、e8 去 `a_scale` 转置（strided gather 84.3 MiB vs 2.9 MiB）、e8 chunk_n L2 调度、qwen 混合 BN512/BN256 尾波切分（尾波 max/avg 1.094→1.021 但整体慢 19%）、qwen-b64-up dual128、`num_warps` 2/8、decode BK=384/512、`ds-b256` 同核 BM8/BM16 双形状分支（runtime `aicore timeout 507014`）。
- 语义假设：无效行 `[count, M)` 写入非零/未初始化值（官方 verify 的 `case.verification` 仅比较 valid rows），但所有路径严格限制在 expert 的 `M` 行内，绝不越界或跨组；`M`/`N`/`K` 非对齐或 M 非 16 倍数时走 masked fallback。
- 未在本分支验证：e8/qwen 的 `l2_bypass`/`eviction_policy` 类缓存策略（前端属性不落地）、`extract_slice` UB 计费是否可放宽。

### 下一步

1. 在编译器侧确认 `extract_slice` UB PlanMemory 过保守/重复计费问题（BK≥256 或大块 tile 时 `totalAligned` 5.1e5–8.4e5 > 253,952），或支持 `permute(0,2,1)` 与前端 cache hint；若 256B/512B 行段或 BN=512 可行，`ds-v3-e8-up-masked` / `ds-v3-e8-down-masked` 的 A 重读可大幅下降，是冲 90% 的主要抓手。
2. `qwen3-235b-dec-b256-down` 先真正实现 `count<=16` 分支的 BK=256（`1536 % 256 == 0`，6 次 K 大块 + 256B 行段，单缓冲 UB 约 200 KB），再评估四分之一粒度尾波切分；`ds-v3-dec-b256-*` 用单分支 BM=8 + Split-M 共享 B 替代已超时的同核双形状分支。
3. `qwen3-235b-dec-b256-up`（81.13%）与 `qwen3-235b-dec-b64-down`（82.01%）可试 per-core 显式负载均衡调度（非 naive heavy 桶序），验证 4 点交错 A/B（repeats≥10）后再决定是否保留。
