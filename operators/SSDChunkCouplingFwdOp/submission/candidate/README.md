# SSDChunkCouplingFwdOp 候选复现说明

路线：AscendNPU-IR。候选实现为本轮 perf17 内核快照 `_ssd_chunk_coupling_kernel.py`（sha256 `11050f01863516c7a6eb92be63f601ba2105980b896710c35050c063979279bf`）。它相对 perf13 部署件（`256677b3…`，见 `operators/SSDChunkCouplingFwdOp/kernel/` 快照）只给三条调优路径的 C、B GM→L1 `T.copy` 增加 `l2_cache_ctrl` 缓存提示（row_panel / persistent：C、B 均 `NOTALLOC_KEEP`；half_panel：C `NOTALLOC_KEEP`、B `NORMAL_PREF`），不改计算、掩码、零填充、输出写回与网格；归一化 `asc_load_l2_cache_mode` 后生成源码与基线逐字节相同。

## 依赖与加载

- 实测环境（见上级 `environment.json`）：Ascend950PR_9579；CANN 五组件全部 9.2.0（独立安装的 CANN 9.2.0 toolkit + 950-ops，DRIVER 25.7.rc1.10）；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15。
- 将本目录的 `_ssd_chunk_coupling_kernel.py` 放到运行树的 `tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`（覆盖同位置 perf13 旧版）；或用于替换 `operators/SSDChunkCouplingFwdOp/kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` 快照。
- 官方用例经 `TileOPs-ascend950/benchmarks/api.py` 的 `cases("SSDChunkCouplingFwdOp")` 生成（3 个官方用例、固定种子），实现包装方式：`_ssd_chunk_coupling_kernel(batch, num_chunks, n_groups, chunk_len, d_state, dtype)(C_mat, B_mat)`，作为官方 `Implementation`（tag `perf17`）接入 `workloads.numerics.verify` 与 `benchmarks.ascend.timing` 的计时流程。

## 精度与回归

- 内核自带精度门：`python _ssd_chunk_coupling_kernel.py --level all` → L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`，`[PRECISION_PASS]`。
- 回归测试：`python -m pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q`（perf13 生产回归 8 passed）。
- 官方 manifest 用例 Verify（`Exact(atol=1e-3, rtol=1e-3)`，固定种子）：`mamba2-780m-float16` 通过（max_abs_err 1.22e-4）、`mamba2-grouped-prefill-float16` 通过（max_abs_err 2.44e-4）；`mamba2-2p7b-bfloat16` 未通过（2/2097152 元素 1 个 bf16 ulp 超差，详见 `experience.md`）。

## 性能口径与限制

- `results.jsonl` 为开发口径（`development-only-unlocked`）：预热 3 次、每次采样前 1 GiB flush、15 次独立 `torch_npu.profiler` 采样，取设备执行忙时区间并集均值；未锁频。实测：780m 4.628 µs / MBU 56.65%，grouped 27.253 µs / MBU 173.14%；2p7b 因 Verify 失败按规则不填计时。
- 正式锁频协议（`ascend950-profiler-locked-v1`）尚缺站点 `clock-config` 与适配 `/dev/davinci0` 的 host guard，未采集。
- 780m 与 grouped 单例成绩：780m 未达 90%（16 面板少于 28 核的启动/波次地板）；grouped 名义 MBU 超过 100% 来自 1.6 TB/s 名义分母与 1:1 混合读写峰值口径，非缺陷。
- 原始 perf17 msopprof A/B 证据保留在旧交付仓 `tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf17/perf_opt/`，未随本次提交上传。
