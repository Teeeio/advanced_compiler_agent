# kernel 来源

- 取自 TileOPs ascend950 内核共享候选 commit：`16d32241`（正式基线 `232e4048`）。
- 本目录收录文件：
  - `gemm/grouped.py` (源 `src/tileops/kernels/ascend/gemm/grouped.py`，SHA256 `0c82a45016425a221b635473ad60160c4850a278ce4a3dafb14f2121363919ca`)
  - `moe/grouped_gemm.py` (源 `src/tileops/kernels/ascend/moe/grouped_gemm.py`，SHA256 `d598b66d27beb9675f77e2da0857109f3027fc4bf3462edd14f55a22216cb888`)
  - `moe/call_spec.py` (源 `src/tileops/kernels/moe/call_spec.py`，SHA256 `bac759ea769bc9d09680eb06e937432bbb22fe2b7972564bc038eceaa17c833f`)
  - `ops/moe/staged.py` (源 `src/tileops/ops/moe/staged.py`，SHA256 `cc2ae690cbf3a5f239d4f4f886fb2abb5a47efe3c4bf1df46c94827813e396cd`)
  - `ops/moe/routed_expert/fused_routed_expert.py` (源 `src/tileops/ops/moe/routed_expert/fused_routed_expert.py`，SHA256 `e1a93488a5ee7c4ebdb6626d5bcb1d300f5a6756d17019e7866c04ac898f2081`)

代表性能与正确性证据见 `../perf/`、`../precision/`。
