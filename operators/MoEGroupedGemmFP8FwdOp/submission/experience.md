## 优化原理

`MoEGroupedGemmFP8FwdOp` 是 masked grouped FP8 GEMM（14 例：12 个 decode + 2 个 e8 prefill；每 expert 有效行仅 0–21 行，B 权重占绝大部分访存，访存受限）。本路线为 Triton DSL + OpenTile 编译器栈（OpenTileIR），主线改动：

1. **原生 FP8 Cube**：用 `tl.dot(a_fp8, tl.trans(b_fp8))` 直接走 950PR 的 FP8 矩阵乘路径（OpenTileAS `mmaf`），删掉基线对整张 `a`/`b` 的 fp16 软件解包（2 次额外 launch + `a`/`b` 物化流量），并在 K 每 128 元素块乘上 `a_scale`/`b_scale` 块缩放，保持语义。
2. **persistent 28 核 + masked 稀疏性**：单 kernel 以 `grid=(28,)` 持久调度，核内读取 `layout_metadata[g]`（每 expert 有效行数，clamp 到 M），`if count > 0` 跳过空 expert，只对有效行写回；避免为 0 行做计算/写回。
3. **按 shape 的 tile / 结构分派**：decode 路径用 `BN=512` 双 256-N 块共享 A（`_moe_fp8_decode_bn512b`，`multibuffer=False`）或 `BN=256` 双 128-N dot（`_moe_fp8_decode_dual128`），`qwen3-235b-dec-b256-down` 增加核内 `count<=16 → BM16` 动态分支；e8 用 `BN=256` 单 dot + `a_scale` 预转置连续读 + 波次均衡映射；`M`/`N`/`K` 非对齐时回退到 masked 32×32 `_expert`。
4. **活跃 expert 紧致重排**：核内 PIPE_S 标量扫描 `Counts[0..E-1]` 得 `active_E`，只把 `active_E * num_n` 个任务平铺到 28 核，消除空 expert 在 N 维任务不整除 28 时的核间负载不均（如 `ds-v3-dec-b64-up`、`kimi-k2-dec-b64-down`）。

## 实测结果

同条件对比（官方协议：预热 3 次 + 15 次独立 profiler 采样，每次前 1 GiB flush，`mean_device_busy_union_ms`；`workloads.numerics.verify` 对每个 case 全部输出校验）：

- 原始基线（TRI `fp8.py::moe`：2 次 fp16 unpack + 32×32 `_expert`）官方 14 例平均 MBU **0.47%**（MFU 0.08%）。
- 本候选官方 14 例平均 MBU **84.48%**（MFU 11.07%），14/14 verify 通过；相对基线约 **181×**。
- 代表用例：`ds-v3-dec-b64-up` 89.17% → **94.22%**（577.1→546.1 µs）；`kimi-k2-dec-b64-down` 85.05% → **90.09%**（378.4→357.3 µs）；`kimi-k2-dec-b256-up` **92.64%**、`kimi-k2-dec-b256-down` 90.91% → **90.55%**（MBU 口径 0.2026→0.1838 ms 级别差异见 `results.jsonl`）；`qwen3-235b-dec-b256-down` 72.52% → **74.77%**（88.9→87.8 µs，核内 BM16 轻路径）；`ds-v3-e8-up-masked` 64.97%、`ds-v3-e8-down-masked` 72.52%。
- 逐例 15 采样、正确性（checked/total outputs、max_abs_err）、MBU/MFU 复算见同目录 `results.jsonl` 与 `environment.json`。

## 局限与回退

- 目标 90% 未达（平均 84.48%，差 5.52pp）。最弱 `ds-v3-e8-up-masked` 64.97%、`ds-v3-e8-down-masked` 72.52%：PMU 实测 `aic_mte2` 91–97%（per-core ~50 GB/s 已近峰值），主要浪费是 `a` 在 BN=256 下按 16/28 个 n-tile 重读（MTE2 实际 308/161 MiB vs 声明 247/130 MB）；试图放大 BN=512 或 BK=256/512 时被 OpenTileAS 的 UB PlanMemory（`totalAligned` 5.1e5–8.4e5 B > UB 253,952 B，`multibuffer=False` 不降低 extract 峰值）挡住，`permute(0,2,1)` / `tl.split` 不支持，`eviction_policy` / `l2_bypass` 属性未落到 OpenTileIR。`qwen3-235b-dec-b256-down` 74.77% 受 K=1536 短流水、128 任务 4.57 波尾波与 128B 行段 MTE2 限制；其 `count≤16` 分支实际为 BM16/BK128（BK256 未实现）。
- 已实测否决并回退：e8 BN=128、e8 BN=512、e8 BK=256/512 extract、e8 去 `a_scale` 转置（strided gather 84.3 MiB vs 2.9 MiB）、e8 chunk_n L2 调度、qwen 混合 BN512/BN256 尾波切分（尾波 max/avg 1.094→1.021 但整体慢 19%）、qwen-b64-up dual128、`num_warps` 2/8、decode BK=384/512、`ds-b256` 同核 BM8/BM16 双形状分支（runtime `aicore timeout 507014`）。
- 语义假设：无效行 `[count, M)` 写入非零/未初始化值（官方 verify 的 `case.verification` 仅比较 valid rows），但所有路径严格限制在 expert 的 `M` 行内，绝不越界或跨组；`M`/`N`/`K` 非对齐或 M 非 16 倍数时走 masked fallback。
- 未在本分支验证：e8/qwen 的 `l2_bypass`/`eviction_policy` 类缓存策略（前端属性不落地）、`extract_slice` UB 计费是否可放宽。

## 下一步

1. 在编译器侧确认 `extract_slice` UB PlanMemory 过保守/重复计费问题（BK≥256 或大块 tile 时 `totalAligned` 5.1e5–8.4e5 > 253,952），或支持 `permute(0,2,1)` 与前端 cache hint；若 256B/512B 行段或 BN=512 可行，`ds-v3-e8-up-masked` / `ds-v3-e8-down-masked` 的 A 重读可大幅下降，是冲 90% 的主要抓手。
2. `qwen3-235b-dec-b256-down` 先真正实现 `count<=16` 分支的 BK=256（`1536 % 256 == 0`，6 次 K 大块 + 256B 行段，单缓冲 UB 约 200 KB），再评估四分之一粒度尾波切分；`ds-v3-dec-b256-*` 用单分支 BM=8 + Split-M 共享 B 替代已超时的同核双形状分支。
3. `qwen3-235b-dec-b256-up`（81.13%）与 `qwen3-235b-dec-b64-down`（82.01%）可试 per-core 显式负载均衡调度（非 naive heavy 桶序），验证 4 点交错 A/B（repeats≥10）后再决定是否保留。
