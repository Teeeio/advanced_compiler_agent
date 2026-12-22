# kernel 来源

- 任务目录：`examples/ssd_recurrent_opt_r2/`
- 交付件：`perf_opt/SSDRecurrentFwdOp.py`
- sha256：`6dbf93647c45b7bcb6c5aac42266c0835886770e272602c13e2d2441789cba0e`
- 迁移目标：交付仓已有 `src/tileops/kernels/ascend/mamba/scans.py`（本 PR 未改动）
- kernel_commit：`d5ec59a`（仓库树状态，本算子实现为既有）
- 说明：MBU 到顶（99.9%）

## 2026-12-21 生效接入
- 已将交付快照逐字节复制为 `TileOPs-ascend950/src/tileops/kernels/ascend/mamba/ssd_recurrent_snapshot.py`（sha256 6dbf9364…）。
- `TileOPs-ascend950/src/tileops/kernels/ascend/mamba/scans.py::AscendSSDRecurrentKernel.__init__` 改为调用该快照的 `_ssd_decode_kernel(...)(pick_rows(...), 64)`。
- 原 Ascend 实现（scans.py b3f17014…）的 SSDRecurrent 路径不再被 op 使用。
- 官方口径复测：4.958 / 4.923 / 25.099 / 69.188 µs，合计 104.17 µs，算术平均 MFU 0.3190% / MBU 91.37%。
