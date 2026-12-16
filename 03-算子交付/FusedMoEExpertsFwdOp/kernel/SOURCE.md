# kernel 来源

- 取自 TileOPs ascend950 内核；kernel commit：`232e4048`。
- 本目录收录文件：
  - `moe/grouped_gemm.py` (SHA256 `bbe61a5529dd43cee8ee9295d1bd6b66c081f1d88a0aeb6edf07f034cebf6b66`)
  - `moe/indexed_expert.py` (SHA256 `83f8b6e38a647f5e51a354c2db1dc5fac1624becaf43e29bc400facaefd68e47`)
  - `moe/post_permute.py` (SHA256 `b183ac7f3636dc1442be9916c5c3477388978c1e87b0b4a33613ba42467949b7`)
  - `moe/pre_permute.py` (SHA256 `8fe59b364006621d0cc1bc2aab6a836edc37b454fe70ac6ea4678a981ee791bb`)

代表性能与正确性证据见 `../perf/`、`../precision/`。
