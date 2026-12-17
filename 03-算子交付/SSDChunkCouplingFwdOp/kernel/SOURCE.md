# Kernel 来源

- 算子：`SSDChunkCouplingFwdOp`
- 生效实现（生产报告实际导入）：`tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling`

## 快照文件

| 文件 | 来源 | sha256 |
|---|---|---|
| `kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling.py` | `TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling.py` | `3c84e4a26120995e3faaf096e47a0acff005b758a24683a842c69338fdab79e7` |
| `kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/__init__.py` | `TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/__init__.py` | `7887110516961ae554e5a6d1b07f20138b199fe08216e580a85af00c93758e43` |
| `kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/__init__.py` | `TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/__init__.py` | `6aedcd2c5e67d385b9597bc8e8d5386e43578665ed0c182e1b21fadfbaf0d6ec` |
| `kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` | `TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` | `9b6aecaf4bc37893aeb89f253410f3414d4ff68060d83130986f9494be21348d` |

> perf10 组合双缓冲（`cvh/coh` UB + `x1/y1` L0）已采纳为部署生效件；旧版 `183d65c8…` 备份在 `history_version/_ssd_chunk_coupling_kernel_pre_perf10_combo.py`。

## TileOPs-ascend950 落点

> 本 PR 只交付 `examples/TileOPs` 的生效件快照与验收数据；`TileOPs-ascend950` 中的落点如果是旧实现/独立实现，**未在本 PR 中替换为 perf_opt 版**。

- 状态：**已注册**
- 落点：`TileOPs-ascend950/src/tileops/kernels/ascend/mamba/chunks.py`（sha256 `26f35d40c1da23f7…`）
- 说明：已注册：register_kernel_type("SSDChunkCouplingFwdOp", "ascend", AscendSSDChunkCouplingKernel)。

- 生产报告：`20261217_024635_463301_SSDChunkCouplingFwdOp` / `20261217_024840_778011_SSDChunkCouplingFwdOp` / `20261217_024952_053878_SSDChunkCouplingFwdOp`（3 次中位）
