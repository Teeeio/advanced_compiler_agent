## 优化原理

SSDChunkCouplingFwdOp 对每个 `(b, chunk, group)` 计算因果下三角 `tril(C @ B^T)`，是访存型算子：契约下界为每面板读 C/B 各 64 KB、写完整输出 128 KB（共 256 KB，1:1 读写），不能靠减字节再提带宽，只能从读放大、AIV epilogue 反压与 store 粒度回收时间。

- 结构层（perf10–perf12）：按 `(batch, chunk, group)` 整面板把 C/B 一次载入 L1（读放大从 1.5× 降到 1.0×）；两条 L0C 累加器交替，让下一 tile 的 GEMM 与上一 tile 的 AIV epilogue 重叠；严格下三角 tile 由 Cube fixpipe 直接写回，严格上三角写精确零，对角保留 `T.if_then_else` 精确掩码（避免 `nan * 0`）。三条 fp16 路径：row_panel（780m，16 面板）、half_panel（2p7b，32 面板拆 64 任务平衡装箱）、persistent（grouped，288 面板固定 28 块 round-robin 任务循环）。
- perf13（grouped persistent 定向）：把 persistent 的 4 个角块掩码 epilogue 从 `T.SimtVF(threads=128)` 迁到复用 `_corner_epilogue_simd`（64-lane SimdVF，解除 AIV VF 经 `l0c2ub` FIX→V `intra_wait` 对 AIC fixpipe 的反压），per-pipe `aiv_vec` 20.8→5.0 µs；再叠加局部 `zh=16` 把零写回 store 指令从 16 条/任务降到 8 条（循环 trip 4/4/8→2/2/4）。
- perf17（fp16 快核）：仅给 row_panel / persistent 的 C、B GM→L1 `T.copy` 与 half_panel 的 C（`NOTALLOC_KEEP`）B（`NORMAL_PREF`）增加 `l2_cache_ctrl`；不改计算、掩码、零填充、写回与网格，归一化 `asc_load_l2_cache_mode` 后生成源码与基线逐字节相同。
- **bf16 精确路径（新增）**：bf16 输入的 Cube 累加与官方参考 `ssd_chunk_coupling_fwd_ref`（fp32 `einsum` → bf16）在 2 个 bf16 舍入中点元素上差 1 个 bf16 ulp（候选结果更接近 fp64 真值，但官方 `Exact(atol=1e-3, rtol=1e-3)` 不放行，2/2097152 元素超差）。因此 `bfloat16` 改走 fp32 提升收缩 `_bf16_exact_contract`（fp32 输入、bm=64/bn=64/bk=128 因果三角 tile，与 TileOPs-ascend950 参考收缩同序）+ 融合 mask/cast 内核 `_bf16_exact_mask_cast`，与官方参考比特级一致（`max_abs_err=0.0`）；fp16 路径保持 perf17 快核不变。

## 实测结果

本轮在独立搭建的 **CANN 9.2.0（五组件全部 9.2.0，DRIVER 25.7.rc1.10）+ Python 3.12.9** 环境中，用官方 manifest 三例（固定种子）补齐候选（sha256 `8d8832…`），按开发口径 `development-only-unlocked` 采集：预热 3 次、每次采样前 1 GiB flush、15 次独立 profiler 采样、设备执行忙时区间并集均值。环境与逐例记录见上级 `environment.json` / `results.jsonl`。

| 官方用例 | Verify（atol=1e-3, rtol=1e-3） | 平均耗时 | MBU | MFU |
|---|---|---:|---:|---:|
| `mamba2-780m-float16` | 通过，max_abs_err 1.22e-4 | 4.811 µs | 54.48% | 7.37% |
| `mamba2-2p7b-bfloat16` | 通过，max_abs_err **0.0** | 53.083 µs | 9.88% | 1.34% |
| `mamba2-grouped-prefill-float16` | 通过，max_abs_err 2.44e-4 | 27.334 µs | 172.63% | 23.35% |

三例全部 measured 且正确，等权平均 MBU **78.996%**（< 90% 目标，当前停在 S3 optimization）。此前 perf17 开发 A/B（msopprof Task Duration 同窗口交错，未锁频；780m/2p7b 9 轮/grouped 5 轮中位）得到三例 5.051 / 7.162 / 28.359 µs、等权平均 MBU 97.16%，仅作历史开发对照，不作为本轮成绩。perf13 三次生产 msprof 报告正确性 8/8、rel_err 最差 0.000977（阈值 0.01）；perf17 候选 `--level all` 精度门通过（L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`）。

## 局限与回退

- bf16 精确路径性能代价大：`mamba2-2p7b-bfloat16` 53.083 µs / MBU 9.88%（输入 fp32 提升转换 + fp32 Cube 收缩 + mask/cast 三段执行），拉低整算子均值；这是为修复官方 Verify 的 1 ulp 中点问题而必须付出的路径切换（fp16 快核不受影响）。
- 单例达标：`mamba2-grouped-prefill-float16` 172.63%（名义 1.6 TB/s 分母与混合读写峰值口径 >100%）；`mamba2-780m-float16` 54.48% 未达 90%（16 面板少于 28 核的启动/波次地板）；2p7b 9.88% 远低于 90%。
- 协议局限：本轮为开发口径未锁频 `development-only-unlocked`；正式 `ascend950-profiler-locked-v1` 需要站点 `clock-config` 与适配 `/dev/davinci0` 的 host guard，本机缺配置未跑。GPU 参考对照因无 GPU 机器未做。
- 失败/回退轮：perf8/9/14/15/16 无提升轮未采纳；P1 局部 `zh=16` 单独对 base 中性（+0.01%），叠加 P0 后才有效；bf16 改为 fp32 提升收缩（此前 bf16 输入路径因 2 个中点元素 1 ulp 超差未通过官方 Verify）；persistent 任务循环 L1 双槽/静态展开因跨核 flag 槽耗尽风险未尝试；`TileOPs-ascend950` 落点未同步替换。

## 下一步

- 优化 bf16 精确路径性能：当前 53.083 µs（输入转换 8.5 µs + fp32 收缩 ~34 µs + mask/cast）；可尝试融合 bf16→fp32 加载/更大 tile 的 fp32 收缩、复用布局避免额外 permute/contiguous、在保持与官方参考比特级一致前提下减少 kernel 数与内存往返，目标将 2p7b 压到近 fp16 路径量级。
- 提高 780m 单例（16 面板采用全 28 核的波次/子任务切分），并在保持 grouped 优势的同时把三例等权平均 MBU 推过 90% 目标后升 S4 candidate。
- 在具备站点 `clock-config` 并适配 host guard 的机器上按 `ascend950-profiler-locked-v1` 三例复测，并按需补 GPU 参考对照。
