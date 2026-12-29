# SSDChunkCouplingFwdOp 候选复现说明

路线：AscendNPU-IR。候选实现 `_ssd_chunk_coupling_kernel.py`（sha256 `8d883286c568864fc7b6ef544cc47a3bd1b9d0b0a909cc61d40ae91dc3d36a4d`）包含两条路径：

- **fp16 路径**（perf17）：保留 L2 缓存提示快核（相对 perf13 部署件 `256677b3…` 只给三条调优路径的 C、B GM→L1 `T.copy` 增加 `l2_cache_ctrl`，不改计算、掩码、零填充、输出写回与网格）。780m / grouped 官方用例走此路径。
- **bf16 路径**（新增）：`bfloat16` 输入改用 fp32 提升收缩（`_bf16_exact_contract`：fp32 输入、bm=64/bn=64/bk=128 因果三角 tile，与官方 `TileOPs-ascend950` 参考的 fp32 收缩同序）加融合 mask+RN E cast 内核（`_bf16_exact_mask_cast`）。原因：bf16 输入的 Cube 累加与官方参考（fp32 `einsum` → bf16）在 2 个 bf16 舍入中点元素上差 1 个 bf16 ulp（候选更接近 fp64 真值但超出 `Exact(atol=1e-3, rtol=1e-3)`）；fp32 提升路径与官方参考比特级一致（`max_abs_err=0.0`），可稳定通过官方 Verify。

## 依赖与加载

- 实测环境（见上级 `environment.json`）：Ascend950PR_9579；CANN 五组件全部 9.2.0（独立安装的 CANN 9.2.0 toolkit + 950-ops，DRIVER 25.7.rc1.10）；Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15。
- 将本目录的 `_ssd_chunk_coupling_kernel.py` 放到运行树的 `tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`（覆盖同位置旧版）；或用于替换 `operators/SSDChunkCouplingFwdOp/kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` 快照。
- 官方用例经 `TileOPs-ascend950/benchmarks/api.py` 的 `cases("SSDChunkCouplingFwdOp")` 生成（3 个官方用例、固定种子），实现包装方式：`_ssd_chunk_coupling_kernel(batch, num_chunks, n_groups, chunk_len, d_state, dtype)(C_mat, B_mat)`，作为官方 `Implementation`（tag `perf17`）接入 `workloads.numerics.verify` 与 `benchmarks.ascend.timing` 的计时流程。

## 精度与回归

- 官方 manifest 三例 Verify（`Exact(atol=1e-3, rtol=1e-3)`，固定种子）全部通过：`mamba2-780m-float16`（max_abs_err 1.22e-4）、`mamba2-2p7b-bfloat16`（max_abs_err 0.0）、`mamba2-grouped-prefill-float16`（max_abs_err 2.44e-4）。
- 内核自带精度门 `python _ssd_chunk_coupling_kernel.py --level all` 与 pytest 回归 `python -m pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q`：perf17 候选此前通过（L0 9/9、L1 8/8、L2 4/4、boundary 10/10、max_diff=0.125；perf13 生产回归 8 passed）；本次加入 bf16 fp32 提升路径后官方三例 Verify 已复测通过。

## 性能口径与限制

- `results.jsonl` 为开发口径（`development-only-unlocked`）：预热 3 次、每次采样前 1 GiB flush、15 次独立 `torch_npu.profiler` 采样，取设备执行忙时区间并集均值；未锁频。
- 官方三例实测：`mamba2-780m-float16` 4.811 µs / MBU 54.48%；`mamba2-2p7b-bfloat16` 53.083 µs / MBU 9.88%（fp32 提升路径较慢）；`mamba2-grouped-prefill-float16` 27.334 µs / MBU 172.63%；三例等权平均 MBU 79.00%（< 90% 目标，故当前为 S3 optimization）。
- 正式锁频协议（`ascend950-profiler-locked-v1`）尚缺站点 `clock-config` 与适配 `/dev/davinci0` 的 host guard，未采集；GPU 参考对照因无 GPU 机器未做。
- 原始 perf17 msopprof A/B 证据保留在旧交付仓 `tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf17/perf_opt/`，未随本次提交上传。
