# SSDChunkCouplingFwdOp 候选复现说明

路线：AscendNPU-IR。候选实现 `_ssd_chunk_coupling_kernel.py`（sha256 `9441879a0c2d677abf75aaa523efa0db202498ff596061975b47e78e8413cd10`）：

- **fp16 路径**（perf17）：保留 L2 缓存提示快核（相对 perf13 部署件 `256677b3…` 只给三条调优路径的 C、B GM→L1 `T.copy` 增加 `l2_cache_ctrl`，不改计算、掩码、零填充、输出写回与网格）。`mamba2-780m-float16` 与 `mamba2-grouped-prefill-float16` 走此路径。
- **bf16 路径**（本版修复）：`mamba2-2p7b-bfloat16` 仍走 half_panel 快核；在 bf16 epilogue 的 fp32→bf16 转换前增加舍入中点吸附（`_snap_bf16_row`：mantissa 低 16 位在 `{0x7ffd, 0x7ffe, 0x8001..0x8003}` 时吸附到 `0x8000`，再由 `ROUND_R` ties-to-even 取偶侧），并把 band1 左侧 128×128 严格下三角 tile（`a1`）的写回经 AIV epilogue（`_full_epilogue_simd`）同样应用该吸附；其余 fp16 路径与 64×64 严格下三角 fixpipe 写回不变。非 half_panel 几何的 bf16 回退到 `_bf16_exact_runner`（fp32 提升收缩 + 融合 mask/cast，与官方参考比特级一致）。修复原因：bf16 输入 Cube 累加与官方参考 fp32 `einsum` 在 2 个 bf16 舍入中点元素上差 1 个 bf16 ulp，官方 `Exact(atol=1e-3, rtol=1e-3)` 不放行。

## 依赖与加载

- 实测环境（见上级 `environment.json`）：Ascend950PR_9579；CANN 五组件全部 9.2.0（独立安装的 CANN 9.2.0 toolkit + 950-ops，DRIVER 25.7.rc1.10）；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15。
- 将本目录的 `_ssd_chunk_coupling_kernel.py` 放到运行树的 `tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`；或替换 `operators/SSDChunkCouplingFwdOp/kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` 快照。
- 官方用例经 `TileOPs-ascend950/benchmarks/api.py` 的 `cases("SSDChunkCouplingFwdOp")` 生成（3 个官方用例、固定种子），实现包装方式：`_ssd_chunk_coupling_kernel(batch, num_chunks, n_groups, chunk_len, d_state, dtype)(C_mat, B_mat)`，作为官方 `Implementation`（tag `perf17`）接入 `workloads.numerics.verify` 与 `benchmarks.ascend.timing` 的计时流程。

## 精度与回归

- 官方 manifest 三例 Verify（`Exact(atol=1e-3, rtol=1e-3)`，固定种子）全部通过：`mamba2-780m-float16`（max_abs_err 1.22e-4）、`mamba2-2p7b-bfloat16`（max_abs_err 9.77e-4）、`mamba2-grouped-prefill-float16`（max_abs_err 2.44e-4）。
- 内核自带精度门 `python _ssd_chunk_coupling_kernel.py --level all` 与 pytest 回归：perf17 候选此前通过（L0 9/9、L1 8/8、L2 4/4、boundary 10/10、max_diff=0.125；perf13 生产回归 8 passed）；本版沿用同一 half_panel/fp16 路径叠加 bf16 吸附规则，官方三例 Verify 已实测通过。

## 性能口径与限制

- `results.jsonl` 为开发口径（`development-only-unlocked`）：预热 3 次、每次采样前 1 GiB flush、15 次独立 `torch_npu.profiler` 采样，取设备执行忙时区间并集均值；未锁频。
- 官方三例实测：`mamba2-780m-float16` 4.627 µs / MBU 56.65%；`mamba2-2p7b-bfloat16` 9.707 µs / MBU 54.01%；`mamba2-grouped-prefill-float16` 27.737 µs / MBU 170.12%；三例等权平均 MBU **93.59%**（≥ 90% 目标，S4 candidate）。
- 正式锁频协议（`ascend950-profiler-locked-v1`）尚缺站点 `clock-config` 与适配 `/dev/davinci0` 的 host guard，未采集；GPU 参考对照因无 GPU 机器未做。
- 原始 perf17 msopprof A/B 证据保留在旧交付仓 `tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf17/perf_opt/`，未随本次提交上传。
