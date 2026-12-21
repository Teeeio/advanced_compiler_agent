# kernel 来源

- 任务目录：`examples/top_k_mask_opt_r7/`
- 交付件：`perf_opt/TopKMaskFwdOp.py`
- sha256：`7987d1795b17941d8ab51fdaadde2d78048d4bcbf9f77f5ff63f9fe7f76e2075`
- 迁移目标：交付仓已有 `src/tileops/kernels/ascend/sampling/top_k_split.py`（本 PR 未改动）
- kernel_commit：`d5ec59a`（仓库树状态，本算子实现为既有）
- 说明：官方 9 例已测；wrapper 重编译已修（82 ms -> 0.29 ms）

## 2026-12-21 生效接入
- 已将交付快照逐字节复制为 `TileOPs-ascend950/src/tileops/kernels/ascend/sampling/top_k_mask_snapshot.py`（sha256 7987d179…）。
- 新增 `TileOPs-ascend950/src/tileops/kernels/ascend/sampling/top_k_snapshot_kernels.py`：`AscendTopKMaskSnapshotKernel` 注册为 `register_kernel_type("TopKMaskFwdOp", "ascend", …)`。
- `masks.py` 中本算子 `"ascend"` 旧注册已注释，`top_k_split.py` 中 `"ascend_histogram"` 注册已停用（本行为 `# asc_h_retired: ` 前缀），`sampling/__init__.py` 导入 wrapper 模块。
- 官方口径复测：15.008 / 48.251 / 40.300 / 120.449 / 120.405 / 78.077 / 59.750 / 8.329 / 16.860 µs，合计 507.43 µs，算术平均 MFU 0.0841% / MBU 40.56%。
