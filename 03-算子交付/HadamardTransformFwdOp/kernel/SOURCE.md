# kernel 来源

- 取自 TileOPs ascend950 内核；kernel commit：`cd7696dd`。
- 本目录收录文件：
  - `transform/hadamard.py` (SHA256 `2467bdcb578d8f070e9b35267a839a25f78c329eca8f66e327268209001a081b`)
  - `transform/hadamard_fp16.py` (SHA256 `ed5c0fc89a0c8b2f771c2146273acd46c979cc9273b1c91dfb4d999efcc2987d`)
  - `transform/hadamard_schedule.py` (SHA256 `b38cdb800d80ee6ccb8309f0f914afc175645afbd71683d2ce313bdaf862b9da`)

代表性能与正确性证据见 `../perf/`、`../precision/`。
