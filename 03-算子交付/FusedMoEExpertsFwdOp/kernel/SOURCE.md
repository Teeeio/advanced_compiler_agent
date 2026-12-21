# kernel 来源

- 取自 TileOPs ascend950 内核共享候选 commit：`16d32241`（正式基线 `232e4048`）；`gemm/grouped.py`、`moe/grouped_gemm.py`、`moe/post_permute.py`、`moe/pre_permute.py`、`moe/down_post_mega.py`、`moe/pre_gate_up_mega.py` 另含 2026-12-21 开发期改动（含 §44–§45：L2 缓存提示体系、seen 位图去 Out 清零、post 直写、qwen3 pre_gate_up G7 全融合 + split-M、down Out WBH_FV、decode staged 输出提示；最终 dev bench_mbu 平均 MBU 88.528% / MFU 33.669%，官方 Verify 11/11；§46 再接入 qwen3 设备端 metadata-only ExpertOrder（新增 `qwen3_order_mega.py` / `pre_gate_up_order_mega.py` / `down_post_order_mega.py`，小桶 256×256×256 st2 / 大桶 320×192×128 st4，最终 dev 平均 MBU 88.876% / MFU 34.033%，Verify 11/11；§47 split_m 64 对齐切分 pre_gate_up_order 最终 88.889% / MFU 34.065%，Verify 11/11））（ragged M tile 余量 + 自适应 mad_k / L0 版本数；post_permute SIMD 归约覆盖扩宽、K-流式手工双缓冲与 chunk 4 路展开 + X 读取 L2 提示；pre_permute 路由核工作量预算 + 大 routes 三阶段宽路由核（hist/prefix/scatter）+ scatter row 双缓冲 + X 读取 L2 提示；gpt-oss 160×384/160×320 与 gate_up 192×320；ds-v3 down 160×320 N-tail；qwen3 down 320×192 N-tail + split-M L0A 双累加器 + stages=4/tile_k=128；qwen3 gate_up silu_tail 4 累加器 split-M + k128/st4；qwen3-prefill 双桶 M 分流（rows≤256 用 256×256 静态核，大专家沿用 320×192 核，写同一输出 buffer）；全部 m-grouped 程序专家定位改单调游标；全部 m-grouped 程序的权重 B GM→L1 读取加 `l2_cache_ctrl="NOTALLOC_KEEP"` L2 提示，见 `../perf/opt_log.md` §5–§9、§15–§24，未经锁频正式 A/B）。另含 2026-12-21 生产 MegaPass 接入：`down_post_mega.py` / `pre_gate_up_mega.py` 与 `fused_routed_expert.py` 分派（依赖补丁版 TileLang 的 ScopedMix 能力；缺失时自动回退原 staged 路径），全量 11 例官方 Verify 通过，dev bench_mbu 平均 MBU 85.10%→85.866%，见 `../perf/opt_log.md` §35–§41。
- 本目录收录文件：
  - `gemm/grouped.py` (源 `src/tileops/kernels/ascend/gemm/grouped.py`，SHA256 `55b625d7857579934f4815a0f1b1c6e19e049c0c2be965914cb9be83fea444da`)
  - `moe/grouped_gemm.py` (源 `src/tileops/kernels/ascend/moe/grouped_gemm.py`，SHA256 `58daddeb85077800ba750e4089483b434eddbad64e7e27718d0f82f0114e8c6a`)
  - `moe/post_permute.py` (源 `src/tileops/kernels/ascend/moe/post_permute.py`，SHA256 `f2f86855eca2ce4956dc3a50c95a39ee886b8085a1c68ec855caec64983f165e`)
  - `moe/pre_permute.py` (源 `src/tileops/kernels/ascend/moe/pre_permute.py`，SHA256 `dc25028f65b59d95051d8648e922c1eb917bcfb4d004076660515aa1da884162`)
  - `moe/down_post_mega.py` (源 `src/tileops/kernels/ascend/moe/down_post_mega.py`，SHA256 `94d547733430f4ecb3f6ec11de4b47248d4187b71791291204e2f874581ad59b`)
  - `moe/pre_gate_up_mega.py` (源 `src/tileops/kernels/ascend/moe/pre_gate_up_mega.py`，SHA256 `aeceed0706ea461565fcbca298d1a42cd68ca8847ebfc2d8e90eb12890a86e39`)
  - `moe/pre_gate_up_order_mega.py` (源 `src/tileops/kernels/ascend/moe/pre_gate_up_order_mega.py`，SHA256 `5d3cb591cd829c77a6aba792ce30b7d5ba5db9d241a3adda540f3e4a094b21f8`)
  - `moe/down_post_order_mega.py` (源 `src/tileops/kernels/ascend/moe/down_post_order_mega.py`，SHA256 `65b2abf03373bae04f13d86b8f424547dccff10c3a78d8b64e95a3baf37be4a5`)
  - `moe/qwen3_order_mega.py` (源 `src/tileops/kernels/ascend/moe/qwen3_order_mega.py`，SHA256 `b4ae67c7379aeccc2265a4f035eb764fd3ede5e390dd27bc0606f97d344ee1f6`)
  - `moe/call_spec.py` (源 `src/tileops/kernels/moe/call_spec.py`，SHA256 `bac759ea769bc9d09680eb06e937432bbb22fe2b7972564bc038eceaa17c833f`)
  - `ops/moe/staged.py` (源 `src/tileops/ops/moe/staged.py`，SHA256 `cc2ae690cbf3a5f239d4f4f886fb2abb5a47efe3c4bf1df46c94827813e396cd`)
  - `ops/moe/routed_expert/fused_routed_expert.py` (源 `src/tileops/ops/moe/routed_expert/fused_routed_expert.py`，SHA256 `87bd16b56209acc02c101b79f423d2079c2c94a1b237db3a47b4b6a599776188`)
未改动但相关的内核快照：
  - `moe/indexed_expert.py` (SHA256 `83f8b6e38a647f5e51a354c2db1dc5fac1624becaf43e29bc400facaefd68e47`)

代表性能与正确性证据见 `../perf/`、`../precision/`。
