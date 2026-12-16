# kernel 来源

- 取自 TileOPs ascend950 内核；kernel commit：`232e4048`。
- 本目录收录文件：
  - `moe/grouped_gemm.py` (SHA256 `bbe61a5529dd43cee8ee9295d1bd6b66c081f1d88a0aeb6edf07f034cebf6b66`)
  - `gemm/grouped.py` (SHA256 `e2262cf4afcdb950556d274a610a045200e32ed8ba01455abcb9533cd8114192`)

代表性能与正确性证据见 `../perf/`、`../precision/`。
