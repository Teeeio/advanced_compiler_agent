# kernel 来源

- 取自 TileOPs ascend950 内核候选 commit：`6b56949f`（正式基线 `232e4048`）。
- 本目录收录文件：
  - `transform/hadamard.py` (SHA256 `4936439125df0d80a788a0623d632908e81cc4ff70f3f77e8b46234acbf46a8d`)
  - `transform/hadamard_fp16.py` (SHA256 `ed5c0fc89a0c8b2f771c2146273acd46c979cc9273b1c91dfb4d999efcc2987d`)
  - `transform/hadamard_prefill8192.py` (SHA256 `a84220a79e635030bb663097a71c2fe192e69fc3e2650df43b0569eb31fc9afe`)
  - `transform/hadamard_schedule.py` (SHA256 `b38cdb800d80ee6ccb8309f0f914afc175645afbd71683d2ce313bdaf862b9da`)
- 测试同步更新：`tests/test_hadamard_schedule.py` (SHA256 `9628ef6c697afe33f260275e4ccbb56a440691121287440057131faeae95b8be`)。

代表性能与正确性证据见 `../perf/`、`../precision/`。
