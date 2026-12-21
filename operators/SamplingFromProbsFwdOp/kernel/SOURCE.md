# kernel 生效件

- 来源：`TileOPs-ascend950-v010/src/tileops/`
  - `_kernels/ascend/sampling/draws.py`（parts / select / prepare）
  - `_kernels/ascend/sampling/draw_reduce.py`（SIMD chunk 求和、两段式 draw 扫描、lazy select）
  - `_ops/sampling/sampling_from_probs.py`（算子包装）
- 提交：工作树未提交改动（12-09 grid/流水/缓存 + 12-11 select 两段式扫描 + 12-14 parts 双链/64 KB DMA/3 级流水 + select lazy + host 快速派发）
- 说明：本目录为生效实现快照，可直接与本仓 `TileOPs-ascend950` 同名文件对照；
  12-14 增量补丁见同目录 `sampling_ascend950_20261214.patch`（基于 12-11 快照，应用后与快照逐字节一致）；
  12-11 的见 `xiangmu/sampling-perf-20261211.patch`，12-09 的见 `xiangmu/sampling-perf-20261209.patch`。
