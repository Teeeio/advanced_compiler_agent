# kernel 来源

- 取自 TileOPs ascend950 内核；kernel commit：`232e4048`。
- 本目录收录文件：
  - `gemm/gemm.py` (SHA256 `d4d92578190d6e4a157c131a17243ea00412f81fc8c2dae26d999806da82ed4e`)
  - `gemm/persistent/l1_direct_tail.py` (SHA256 `613483615094e8d4f62d1b146de02e3eacf65aead24dcef05dc6ebbbfd01ce14`)
  - `gemm/persistent/swizzled_persistent.py` (SHA256 `24447e31668acd722c224d5ae5b9720035cf68085d0ea43fa9cdc04684274b70`)

代表性能与正确性证据见 `../perf/`、`../precision/`。
