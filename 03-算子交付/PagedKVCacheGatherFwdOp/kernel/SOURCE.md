# Kernel 来源

- 算子：`PagedKVCacheGatherFwdOp`
- 来源仓：`yyttt6/TileOPs`，分支 `ascend950`
- 基线 commit：`10f335b`；生效 kernel commit：`4230fb7`（交付快照）
- **2026-12-22/23 优化增量（fanfangfei）**：新增 `paged_cache_gather_l2/v3/v4.py`，并改 `CallSpec`（`total`）与 ops 调用点（仅 V3/V4 打开时传 `total`）

## 快照文件

| 文件 | 来源路径 | sha256 |
|---|---|---|
| `kernel/attention/paged_cache_gather.py` | `src/tileops/kernels/ascend/attention/paged_cache_gather.py` | `0de8183016914525243b1c1dd4d1165166c7f9bae135f6f7ccb3204e6317dc13` |
| `kernel/attention/paged_cache_gather_l2.py` | `src/tileops/kernels/ascend/attention/paged_cache_gather_l2.py` | `3f3d93de5cf7784333db5988fe28fc59f23d3ef188cc9233a453758ec047165d` |
| `kernel/attention/paged_cache_gather_v3.py` | `src/tileops/kernels/ascend/attention/paged_cache_gather_v3.py` | `f4ae8a68403ab0f7d55abfcce7f12e6e50b82d476047db5b2d25aa9050d35b74` |
| `kernel/attention/paged_cache_gather_v4.py` | `src/tileops/kernels/ascend/attention/paged_cache_gather_v4.py` | `8160af4818391d4ad5b253ca39974bb241059f58c728b4a4e3497ca5eb7fdab3` |
| `kernel/ops/attention/paged_cache_gather.py` | `src/tileops/ops/attention/paged_cache_gather.py` | `a5986ba73de0fd8a0341683ec879823f5f3b62f62780ade37875d7eaf5ffe6a9` |
| `kernel/call_spec/attention/paged_cache_gather.py` | `src/tileops/kernels/attention/paged_cache_gather.py` | `42d648144282f6b1ad61a3556f3b248a528d7940a6d4a872f77f1dc52730de5d` |

## 启用方式（门控，落点 `src/tileops/kernels/ascend/__init__.py` 末尾）

| env | 默认 | 作用 |
|---|---|---|
| `TILEOPS_PAGED_KV_CACHE_GATHER_V2` / `_L2` | 0 | 注册 `ascend-pgcgl2`（`paged_cache_gather_l2`）：L2 load4 / store0（v2 是 v3 的别名）|
| `TILEOPS_PAGED_KV_CACHE_GATHER_V3` | 1 | 注册 `ascend-pgcgv3`（`paged_cache_gather_v3`，`preferred_over={ascend, ascend-pgcgl2}`）：L2 load4/store0 + `0<total<=128` 时 rows=8/grid=ceil(total/8) |
| `TILEOPS_PAGED_KV_CACHE_GATHER_V4` | 1 | 注册 `ascend-pgcgv4`（`paged_cache_gather_v4`）：跨 request tile 改为按 request 分段 + 每段按 page 整段 copy（不再逐行 Table 走查）；`128<total<=2048` 用 rows=16 / blocks=min(56, ceil(tiles/2)) |

op 侧：`src/tileops/ops/attention/paged_cache_gather.py` 在 V3/V4 打开时把 `total=dst.shape[0]` 传入 `PagedKVCacheGatherCall`（否则为 0，保持默认 cache key 不变）。

## TileOPs-ascend950 落点

- 状态：**待合并到 `TileOPs-ascend950`（验收仓 vendored 快照为旧版）**
