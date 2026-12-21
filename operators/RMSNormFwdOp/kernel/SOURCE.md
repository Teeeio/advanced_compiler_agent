# kernel 来源

- 取自 TileOPs ascend950 内核；kernel commit：`232e4048`。
- 本目录收录文件：
  - `norm/rms_norm.py` (SHA256 `9b5c1fb3b5f217bd730eb6b81a10e626bff4837ce5a34195648a3b9c9d52e889`)
  - `norm/_rms_dispatch.py` (SHA256 `4c020cd85f93b319fa4974f1544a9bd858d56eb415e1f8a97146b6d46b2d29db`)
  - `norm/_rms_grouped_inverse.py` (SHA256 `af0f1d068b0c05b0bda157815c67e366a5edc5e2ed4ef1f05a874c1278b4d4b4`)
  - `norm/_rms_inplace.py` (SHA256 `3a16f052b1eca33e739157123bfd4f7b14f419642b00d65f6ea4e86270147b9e`)
  - `norm/_rms_resident.py` (SHA256 `93d1d491a1f410a453225afabe08669d03412aee00cb7a90db55a92d1d22191c`)

代表性能与正确性证据见 `../perf/`、`../precision/`。
