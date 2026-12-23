# Kernel 来源

- 算子：`GLARecurrentFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`（GPU 参考实现随仓）
- 生效 kernel commit：`4230fb7`（交付快照）；**2026-12-23 优化增量（fanfangfei）**：在 `4230fb7` 快照上**新增**下列 6 个文件，未改原 3 个文件

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/linear_attention/gla_decode.py` | `src/tileops/kernels/ascend/linear_attention/gla_decode.py` | `f85f1961f664c23a1e9c8a363165f2d7ac671d4078e5e671a529db9b5aab936e` |
| `kernel/linear_attention/gla_decode_simd.py` | `src/tileops/kernels/ascend/linear_attention/gla_decode_simd.py` | `63f2eca6d98e0acbfcc961b10b8cebd3fed242711b69043c2f43e1fa7f06b126` |
| `kernel/linear_attention/gla_decode_multistep_simd.py` | `src/tileops/kernels/ascend/linear_attention/gla_decode_multistep_simd.py` | `41713ff4e4a27ebbdb750c4cb36fd173f01bffe34e4a10cee0e0a0cac4fe3b87` |
| `kernel/linear_attention/gla_decode_l2.py` | `src/tileops/kernels/ascend/linear_attention/gla_decode_l2.py` | `83df8553661ef6acd035d4089a4568884b6abd2bbc67d8a147224abaeeb922f8` |
| `kernel/linear_attention/gla_decode_simd_l2.py` | `src/tileops/kernels/ascend/linear_attention/gla_decode_simd_l2.py` | `00d82c8baf4560dcf2cb58b527836185b88852b5342bdea78874dbe85f7d7348` |
| `kernel/linear_attention/gla_decode_bf16.py` | `src/tileops/kernels/ascend/linear_attention/gla_decode_bf16.py` | `f659540a29761ff842d9ced3f9059118b01e3e7ff5cb3b3078e3ab091f7ed58f` |
| `kernel/linear_attention/gla_decode_simd_bf16.py` | `src/tileops/kernels/ascend/linear_attention/gla_decode_simd_bf16.py` | `1e3bada7733440192b47edb9193587ba771769cda4434dde445f8b1b8c0c5ce3` |
| `kernel/linear_attention/gla_decode_bf16b2.py` | `src/tileops/kernels/ascend/linear_attention/gla_decode_bf16b2.py` | `4992bbbd19d2f0ee8b3a79115e04eb069a7b9c4f91c2c9fd5a47db3a66767d57` |
| `kernel/linear_attention/gla_decode_simd_bf16b2.py` | `src/tileops/kernels/ascend/linear_attention/gla_decode_simd_bf16b2.py` | `078a637f3b26cea023becbd2f97e5406ea8dffa5dafb808059c76d2215cea9a7` |

## 启用方式（门控，落点 `src/tileops/kernels/ascend/__init__.py` 末尾）

| env | 默认 | 作用 |
|---|---|---|
| `TILEOPS_GLA_DECODE` | 1 | 启用交付的 `gla_decode`（simd body）并注册为 key `ascend` |
| `TILEOPS_GLA_L2` | 1 | 注册 `ascend-glal2`（`gla_decode_l2` + `gla_decode_simd_l2`）：NewState 的 store `l2_cache_ctrl` 由 4 改 0（写分配）；refusal 让非 128×128 / 非 16bit / 多步 / (batch=1 且 heads≤16) 回落 `ascend` |
| `TILEOPS_GLA_BF16` | 1 | 注册 `ascend-glabf16`（`gla_decode_bf16` + `gla_decode_simd_bf16`）：batch=1 的 bfloat16 形状用 bf16 state 更新，row VF 每行 11 条向量指令（fp32 路径 16 条） |
| `TILEOPS_GLA_BF16B2` | 1 | 注册 `ascend-glabf16b2`（`gla_decode_bf16b2` + `gla_decode_simd_bf16b2`）：state 与 readout 全 bf16，row VF 每行 8 条向量指令（DK 奇偶 2 条累加链）；b1+b8 全接 |

注册方式：`from tileops.kernels.ascend.linear_attention import <module>`（模块 import 时调用 `register_kernel_type`；路由按 `preferred_over` + `refusal` 选 key）。门控块见本同步仓 `work/perf/ops/full/18-GLARecurrentFwdOp.md` 与 note-about。

## TileOPs-ascend950 落点

- 状态：**待合并到 `TileOPs-ascend950`（验收仓 vendored 快照为旧版）**
- 本次交付为 `TileOPs`（开发仓）快照 + 门控说明；验收仓 `TileOPs-ascend950` 的 `src/tileops/kernels/ascend/` 需按上表合入。
