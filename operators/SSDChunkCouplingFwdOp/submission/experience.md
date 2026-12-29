## 优化原理

SSDChunkCouplingFwdOp 对每个 `(b, chunk, group)` 计算因果下三角 `tril(C @ B^T)`，是访存型算子：契约下界为每面板读 C/B 各 64 KB、写完整输出 128 KB（共 256 KB，1:1 读写），不能靠减字节再提带宽，只能从读放大、AIV epilogue 反压与 store 粒度回收时间。

- 结构层（perf10–perf12）：按 `(batch, chunk, group)` 整面板把 C/B 一次载入 L1（读放大从 1.5× 降到 1.0×）；两条 L0C 累加器交替，让下一 tile 的 GEMM 与上一 tile 的 AIV epilogue 重叠；严格下三角 tile 由 Cube fixpipe 直接写回，严格上三角写精确零，对角保留 `T.if_then_else` 精确掩码（避免 `nan * 0`）。三条路径：row_panel（780m，16 面板）、half_panel（2p7b，32 面板拆 64 任务平衡装箱）、persistent（grouped，288 面板固定 28 块 round-robin 任务循环）。
- perf13（grouped persistent 定向）：把 persistent 的 4 个角块掩码 epilogue 从 `T.SimtVF(threads=128)` 迁到复用 `_corner_epilogue_simd`（64-lane SimdVF，解除 AIV VF 经 `l0c2ub` FIX→V `intra_wait` 对 AIC fixpipe 的反压），per-pipe `aiv_vec` 20.8→5.0 µs；再叠加局部 `zh=16` 把零写回 store 指令从 16 条/任务降到 8 条（循环 trip 4/4/8→2/2/4，burst 行 8→16）。
- perf17（当前候选）：仅给 row_panel / persistent 的 C、B GM→L1 `T.copy` 与 half_panel 的 C（`NOTALLOC_KEEP`）B（`NORMAL_PREF`）增加 `l2_cache_ctrl`；不改计算、掩码、零填充、写回与网格，归一化 `asc_load_l2_cache_mode` 后生成源码与基线逐字节相同。L2 策略是独立于 tile/结构优化的低成本维度。

## 实测结果

本轮在独立搭建的 **CANN 9.2.0（五组件全部 9.2.0，DRIVER 25.7.rc1.10）+ Python 3.12.9** 环境中，用官方 manifest 三例（固定种子）对 perf17 候选按开发口径 `development-only-unlocked` 采集：预热 3 次、每次采样前 1 GiB flush、15 次独立 profiler 采样、设备执行忙时区间并集均值。环境与逐例记录见上级 `environment.json` / `results.jsonl`。

| 官方用例 | Verify（atol=1e-3, rtol=1e-3） | 平均耗时 | MBU | MFU |
|---|---|---:|---:|---:|
| `mamba2-780m-float16` | 通过，max_abs_err 1.22e-4 | 4.628 µs | 56.65% | 7.66% |
| `mamba2-2p7b-bfloat16` | **未通过**：2/2097152 元素超出容差，max_abs_err 0.001953125（1 个 bf16 ulp） | 按规则不记录 | — | — |
| `mamba2-grouped-prefill-float16` | 通过，max_abs_err 2.44e-4 | 27.253 µs | 173.14% | 23.42% |

`mamba2-2p7b-bfloat16` 的失败经诊断确认是 bf16 舍入边界问题，而非候选实现缺陷：候选输出相对 fp64 真值 `0/2097152` 元素超差（max_diff 2.44e-4）；官方参考实现（NPU/CPU 的 fp32 `einsum` 后转 bf16）相对同一 fp64 真值同样有 `2/2097152` 元素相差 1 ulp（0.001953125）。`Exact(atol=1e-3, rtol=1e-3)` 在该量级小于 1 个 bf16 ulp，属于容差/参考口径分歧，需维护者确认。

历史 perf17 开发 A/B（`msopprof Task Duration` 同窗口交错，未锁频；780m/2p7b 9 轮、grouped 5 轮中位）此前得到三例中位 5.051 / 7.162 / 28.359 µs，等权平均 MBU 97.16%——仅作开发对照，**不作为本轮官方用例成绩**。perf13 三次生产 msprof 报告正确性 8/8、rel_err 最差 0.000977（阈值 0.01）；perf17 候选 `--level all` 精度门通过（L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`）。

## 局限与回退

- 官方 Verify 阻塞：`mamba2-2p7b-bfloat16` 因 2 个元素 1 bf16 ulp 超过 `atol=1e-3`，按规则保留为 failed、不记录计时；S4 要求全量正确，当前只能停在 S3。
- 单例达标：`mamba2-780m-float16` 56.65%（16 面板 < 28 核的启动/波次地板）与 grouped 173.14%（名义 1.6 TB/s 分母与 1:1 混合读写峰值口径所致 >100%）单例未按 90% 线判定，且 2p7b 无有效成绩，整算子暂无全量均值。
- 协议局限：本轮为开发口径未锁频 `development-only-unlocked`；正式 `ascend950-profiler-locked-v1` 需要站点 `clock-config` 与适配 `/dev/davinci0` 的 host guard，本机缺配置未跑。GPU 参考对照因无 GPU 机器未做。
- 失败/回退轮：perf8/9/14/15/16 无提升轮未采纳；P1 局部 `zh=16` 单独对 base 中性（+0.01%），叠加 P0 后才有效；persistent 任务循环 L1 双槽/静态展开因跨核 flag 槽耗尽风险未尝试；`TileOPs-ascend950` 落点未同步替换为 perf_opt 版。

## 下一步

- 请维护者确认 `mamba2-2p7b-bfloat16` 的 bf16 容差/参考口径（候选相对 fp64 真值 0 超差，参考 fp32 einsum 相对 fp64 真值同样 2 元素 1 ulp 超差）；若确认放宽或修正参考/容差，即补测该例 15 样本，三例全部正确且等权平均 MBU ≥ 90% 时升级 S4 candidate。
- 在具备站点 `clock-config` 并适配 host guard 的机器上按 `ascend950-profiler-locked-v1` 三例复测，并按需补 GPU 参考对照。
- 780m 继续优化启动/波次地板（16 面板）与 2p7b 装箱下界，目标在保持 grouped 优势的同时提高单项 MBU。
