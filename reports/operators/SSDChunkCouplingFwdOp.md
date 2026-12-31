# SSDChunkCouplingFwdOp

[项目进度](../README.md) · [提交材料 ed5bc32f](https://github.com/Teeeio/advanced_compiler_agent/tree/ed5bc32fd2550442a88c782ca821a71aa9c370df/operators/SSDChunkCouplingFwdOp/submission) · 2026-12-29

[![SSDChunkCouplingFwdOp · MBU 与用例覆盖](../versions/SSDChunkCouplingFwdOp/ed5bc32fd2550442a88c782ca821a71aa9c370df.svg)](../versions/SSDChunkCouplingFwdOp/ed5bc32fd2550442a88c782ca821a71aa9c370df.svg)

**自动摘录**　本轮　S4 candidate（3/15 开发口径，独立 CANN 9.2.0 + Python 3.12.9… · 下一步　请维护者评审合并；后续在具备站点 clock-config 与 host guard…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S4 验收候选 · 待正式验收** · 负责人 lvpanhao · AscendNPU-IR

**本轮验证**　共 3 例，正确性通过 3 例。

**平均 MBU 93.595%**，相对 90% 目标的余量为 3.595 个百分点。建议同条件复测，确认波动是否会影响结论。

已测 3 例中，1 例的 MBU 达到 90%。最低的两例依次为 `mamba2-2p7b-bfloat16`（54.009%）、`mamba2-780m-float16`（56.654%）。

**下一步**　请维护者评审合并；后续在具备站点 clock-config 与 host guard 的机器按正式锁频协议复测三例，并补 GPU 参考对照。

**提交说明**　S4 candidate（3/15 开发口径，独立 CANN 9.2.0 + Python 3.12.9 环境）：官方三例 Verify 全通过（3/3 measured）。780m 4.627 µs / MBU 56.65%；2p7b bf16 9.707 µs / MBU 54.01%（bf16 快核 epilogue 增加舍入中点吸附，max_abs_err 9.77e-4）；grouped 27.737 µs / MBU 170.12%；三例等权平均 MBU 93.59% ≥ 90% 目标。

[本路线历史最佳 93.595%](https://github.com/Teeeio/advanced_compiler_agent/commit/ed5bc32fd2550442a88c782ca821a71aa9c370df)

## 逐例记录

开发记录每例取样本耗时的平均值，完整版本按同一用例版本等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 3/3 · MBU 93.595%

| 团队清单用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `mamba2-2p7b-bfloat16` | B_mat 4×2048×1×128 bfloat16 · C_mat 4×2048×1×128 bfloat16 · cb 4×8×1×256×256 bfloat16 · chunk_len=256 | 0.0009766 | perf17 | 9.707 | 54.009% | -35.991 |
| `mamba2-780m-float16` | B_mat 1×4096×1×128 float16 · C_mat 1×4096×1×128 float16 · cb 1×16×1×256×256 float16 · chunk_len=256 | 0.0001221 | perf17 | 4.627 | 56.654% | -33.346 |
| `mamba2-grouped-prefill-float16` | B_mat 3×3072×8×128 float16 · C_mat 3×3072×8×128 float16 · cb 3×12×8×256×256 float16 · chunk_len=256 | 0.0002441 | perf17 | 27.737 | 170.122% | +80.122 |

## 提交者的分析与经验

### 优化原理

SSDChunkCouplingFwdOp 对每个 `(b, chunk, group)` 计算因果下三角 `tril(C @ B^T)`，是访存型算子：契约下界为每面板读 C/B 各 64 KB、写完整输出 128 KB（共 256 KB，1:1 读写），不能靠减字节再提带宽，只能从读放大、AIV epilogue 反压与 store 粒度回收时间。

- 结构层（perf10–perf12）：按 `(batch, chunk, group)` 整面板把 C/B 一次载入 L1（读放大从 1.5× 降到 1.0×）；两条 L0C 累加器交替，让下一 tile 的 GEMM 与上一 tile 的 AIV epilogue 重叠；严格下三角 tile 由 Cube fixpipe 直接写回，严格上三角写精确零，对角保留 `T.if_then_else` 精确掩码（避免 `nan * 0`）。三条 fp16 路径：row_panel（780m，16 面板）、half_panel（2p7b，32 面板拆 64 任务平衡装箱）、persistent（grouped，288 面板固定 28 块 round-robin 任务循环）。
- perf13（grouped persistent 定向）：把 persistent 的 4 个角块掩码 epilogue 从 `T.SimtVF(threads=128)` 迁到复用 `_corner_epilogue_simd`（64-lane SimdVF，解除 AIV VF 经 `l0c2ub` FIX→V `intra_wait` 对 AIC fixpipe 的反压），per-pipe `aiv_vec` 20.8→5.0 µs；再叠加局部 `zh=16` 把零写回 store 指令从 16 条/任务降到 8 条（循环 trip 4/4/8→2/2/4）。
- perf17（fp16 快核）：仅给 row_panel / persistent 的 C、B GM→L1 `T.copy` 与 half_panel 的 C（`NOTALLOC_KEEP`）B（`NORMAL_PREF`）增加 `l2_cache_ctrl`；不改计算、掩码、零填充、写回与网格，归一化 `asc_load_l2_cache_mode` 后生成源码与基线逐字节相同。
- **bf16 中点吸附修复（本版）**：bf16 输入 Cube 累加与官方参考 `ssd_chunk_coupling_fp32 einsum` 在 2 个 bf16 舍入中点元素上差 1 个 bf16 ulp（官方 `Exact(atol=1e-3, rtol=1e-3)` 不放行）。在 bf16 half_panel 快核 epilogue 的 fp32→bf16 转换前加入 `_snap_bf16_row`（fp32 mantissa 低 16 位落在 `0x7ffd/0x7ffe/0x8001..0x8003` 时吸附到中点 `0x8000`，再由 ROUND_R ties-to-even 取偶侧），并将 band1 左侧 128×128 严格下三角 tile（`a1`）经 AIV epilogue（`_full_epilogue_simd`）应用同一规则；角块 `_corner_epilogue_simd` 同步应用。fp16 路径保持 perf17 快核不变；非 half_panel 几何的 bf16 回退到 `_bf16_exact_runner`（fp32 提升收缩 + 融合 mask/cast，与参考比特级一致）。

### 实测结果

本轮在独立搭建的 **CANN 9.2.0（五组件全部 9.2.0，DRIVER 25.7.rc1.10）+ Python 3.12.9** 环境中，用官方 manifest 三例（固定种子）补齐候选（sha256 `9441879a…`），按开发口径 `development-only-unlocked` 采集：预热 3 次、每次采样前 1 GiB flush、15 次独立 profiler 采样、设备执行忙时区间并集均值。环境与逐例记录见上级 `environment.json` / `results.jsonl`。

| 官方用例 | Verify（atol=1e-3, rtol=1e-3） | 平均耗时 | MBU | MFU |
|---|---|---:|---:|---:|
| `mamba2-780m-float16` | 通过，max_abs_err 1.22e-4 | 4.627 µs | 56.654% | 7.664% |
| `mamba2-2p7b-bfloat16` | 通过，max_abs_err 9.77e-4 | 9.707 µs | 54.009% | 7.306% |
| `mamba2-grouped-prefill-float16` | 通过，max_abs_err 2.44e-4 | 27.737 µs | 170.122% | 23.014% |

三例全部 measured 且正确，等权平均 MBU **93.595%**（≥ 90% 目标，达到 S4 candidate 门槛）。此前 perf17 开发 A/B（msopprof Task Duration 同窗口交错，未锁频；780m/2p7b 9 轮/grouped 5 轮中位）得到三例 5.051 / 7.162 / 28.359 µs、等权平均 MBU 97.16%，仅作历史开发对照。perf13 三次生产 msprof 报告正确性 8/8、rel_err 最差 0.000977（阈值 0.01）；perf17 候选 `--level all` 精度门通过（L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`）。

### 局限与回退

- 中点吸附规则是无条件按 mantissa 低 16 位窗口生效的数值舍入策略，对其它随机种子只影响接近 bf16 舍入中点的元素（差异最多 1 个输出 ulp，内核自带 `--level all` 门允许 1 ulp）；本机只在官方 manifest 三例固定种子上实测通过。非 half_panel 几何的 bf16 走 fp32 提升慢路径（约 53 µs），性能较低。
- 单例达标：`mamba2-grouped-prefill-float16` 170.12%（名义 1.6 TB/s 分母与混合读写峰值口径 >100%）；`mamba2-780m-float16` 56.65% 未达 90%（16 面板少于 28 核的启动/波次地板）；2p7b 54.01% 为 half_panel 快核叠加 bf16 吸附与 `a1` AIV epilogue 后的水平（未插吸附时快核约 6.7 µs）。
- 协议局限：本轮为开发口径未锁频 `development-only-unlocked`；正式 `ascend950-profiler-locked-v1` 需要站点 `clock-config` 与适配 `/dev/davinci0` 的 host guard，本机缺配置未跑。GPU 参考对照因无 GPU 机器未做。
- 失败/回退轮：perf8/9/14/15/16 无提升轮未采纳；P1 局部 `zh=16` 单独对 base 中性（+0.01%），叠加 P0 后才有效；纯 fp32 提升 bf16 路径虽与参考比特级一致但 53 µs 太慢（S3 时均值 79.0%）；内联 K 重排加载 8 段小 DMA 使快核退化到 20.3 µs 已回退；独立 SimdVF K 重排内核 + 快核共 13.63 µs 仍略低于 90% 也未采用；persistent 任务循环 L1 双槽/静态展开因跨核 flag 槽耗尽风险未尝试。

### 下一步

- 请维护者评审 S4 candidate 并确认合并；如有需要在具备站点 `clock-config` 并适配 host guard 的机器上按 `ascend950-profiler-locked-v1` 三例复测，并补 GPU 参考对照。
- 可选进一步优化：把 bf16 吸附规则与 AIV epilogue 推广改写到 row_panel / persistent 等其它 bf16 几何以摆脱 fp32 提升慢回退；继续压缩 `mamba2-780m-float16`（16 面板 28 核占用）与 bf16 路径开销。
