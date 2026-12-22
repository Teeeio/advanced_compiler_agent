# kernel 来源

- 任务目录：`examples/top_k_top_p_mask_opt_r5/`
- 交付件：`perf_opt/TopKTopPMaskFwdOp.py`
- sha256：`8056f1ec88689a063a4223c6ab7fadfc0d7d60d75ab56cd1e714920b94319854`
- 迁移目标：交付仓已有 `src/tileops/kernels/ascend/sampling/top_k_split.py`（本 PR 未改动）
- kernel_commit：`d5ec59a`（仓库树状态，本算子实现为既有）
- 说明：W-walk 指令流 69-74%，发射率 1.25 instr/cycle

## 2026-12-21 生效接入
- 已将交付快照逐字节复制为 `TileOPs-ascend950/src/tileops/kernels/ascend/sampling/top_k_top_p_mask_snapshot.py`（sha256 8056f1ec…）。
- 新增 `TileOPs-ascend950/src/tileops/kernels/ascend/sampling/top_k_snapshot_kernels.py`：`AscendTopKTopPMaskSnapshotKernel` 注册为 `register_kernel_type("TopKTopPMaskFwdOp", "ascend", …)`。
- `masks.py` 中本算子 `"ascend"` 旧注册已注释，`top_k_split.py` 中 `"ascend_histogram"` 注册已停用（本行为 `# asc_h_retired: ` 前缀），`sampling/__init__.py` 导入 wrapper 模块。
- 官方口径复测：61.352 / 202.867 / 125.247 / 426.803 / 318.000 / 228.184 / 56.255 / 128.530 µs，合计 1547.24 µs，算术平均 MFU 0.0301% / MBU 14.06%。
