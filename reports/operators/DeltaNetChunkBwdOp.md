# DeltaNetChunkBwdOp

[项目进度](../README.md) · [提交材料 5718f12c](https://github.com/Teeeio/advanced_compiler_agent/tree/5718f12c76ee3648aa27711e5daf3fad90055f9a/operators/DeltaNetChunkBwdOp/submission) · 2026-12-29

[![DeltaNetChunkBwdOp · MBU 与用例覆盖](../versions/DeltaNetChunkBwdOp/5718f12c76ee3648aa27711e5daf3fad90055f9a.svg)](../versions/DeltaNetChunkBwdOp/5718f12c76ee3648aa27711e5daf3fad90055f9a.svg)

**自动摘录**　本轮　S3 性能优化（开发口径）：9/9 正确且已测，max_abs_err ≤ 0.001953；平均 MBU… · 下一步　保持当前最终生产实现并记录递推段逐块串行同步链、带宽未饱和瓶颈；后续评估递推分段/流水重叠或转…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 guoyihua · AscendNPU-IR

**本轮验证**　共 9 例，正确性通过 9 例。

**平均 MBU 24.677%**，距 90% 目标还差 65.323 个百分点。

已测 9 例中，0 例的 MBU 达到 90%。最低的两例依次为 `deltanet-1.3b-train-bfloat16`（15.509%）、`train-2k-bfloat16`（23.094%）。

**下一步**　保持当前最终生产实现并记录递推段逐块串行同步链、带宽未饱和瓶颈；后续评估递推分段/流水重叠或转 OpenTileIR，等待正式锁频协议复测。

**提交说明**　S3 性能优化（开发口径）：9/9 正确且已测，max_abs_err ≤ 0.001953；平均 MBU 24.677%、MFU 7.627%，距 MBU 90% 目标差 65.323 个百分点。已更新为最终生产 7 文件快照（含 fused）。

[本路线历史最佳 24.677%](https://github.com/Teeeio/advanced_compiler_agent/commit/5718f12c76ee3648aa27711e5daf3fad90055f9a)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 9/9 · MBU 24.677%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `deltanet-1.3b-train-bfloat16` | Au 1×16×256×64 bfloat16 · Aw 1×16×256×64 bfloat16 · S 1×16×5×128×128 float32 · beta 1×16×256 bfloat16 · chunk_size=64 · dbeta 1×16×256 bfloat16 · dk 1×16×256×128 bfloat16 · do 1×16×256×128 bfloat16 · dq 1×16×256×128 bfloat16 · dv 1×16×256×128 bfloat16 · k 1×16×256×128 bfloat16 · q 1×16×256×128 bfloat16 · u 1×16×256×128 bfloat16 · v 1×16×256×128 bfloat16 · w 1×16×256×128 bfloat16 | 0.001953 | guoyihua | 61.305 | 15.509% | -74.491 |
| `train-16k-bfloat16` | Au 2×4×16384×64 bfloat16 · Aw 2×4×16384×64 bfloat16 · S 2×4×257×64×64 float32 · beta 2×4×16384 bfloat16 · chunk_size=64 · dbeta 2×4×16384 bfloat16 · dk 2×4×16384×64 bfloat16 · do 2×4×16384×64 bfloat16 · dq 2×4×16384×64 bfloat16 · dv 2×4×16384×64 bfloat16 · k 2×4×16384×64 bfloat16 · q 2×4×16384×64 bfloat16 · u 2×4×16384×64 bfloat16 · v 2×4×16384×64 bfloat16 · w 2×4×16384×64 bfloat16 | 0.001953 | guoyihua | 485.269 | 25.980% | -64.020 |
| `train-16k-float16` | Au 2×4×16384×64 float16 · Aw 2×4×16384×64 float16 · S 2×4×257×64×64 float32 · beta 2×4×16384 float16 · chunk_size=64 · dbeta 2×4×16384 float16 · dk 2×4×16384×64 float16 · do 2×4×16384×64 float16 · dq 2×4×16384×64 float16 · dv 2×4×16384×64 float16 · k 2×4×16384×64 float16 · q 2×4×16384×64 float16 · u 2×4×16384×64 float16 · v 2×4×16384×64 float16 · w 2×4×16384×64 float16 | 0.0002441 | guoyihua | 440.664 | 28.610% | -61.390 |
| `train-2k-bfloat16` | Au 2×4×2048×64 bfloat16 · Aw 2×4×2048×64 bfloat16 · S 2×4×33×64×64 float32 · beta 2×4×2048 bfloat16 · chunk_size=64 · dbeta 2×4×2048 bfloat16 · dk 2×4×2048×64 bfloat16 · do 2×4×2048×64 bfloat16 · dq 2×4×2048×64 bfloat16 · dv 2×4×2048×64 bfloat16 · k 2×4×2048×64 bfloat16 · q 2×4×2048×64 bfloat16 · u 2×4×2048×64 bfloat16 · v 2×4×2048×64 bfloat16 · w 2×4×2048×64 bfloat16 | 0.001953 | guoyihua | 68.551 | 23.094% | -66.906 |
| `train-2k-float16` | Au 2×4×2048×64 float16 · Aw 2×4×2048×64 float16 · S 2×4×33×64×64 float32 · beta 2×4×2048 float16 · chunk_size=64 · dbeta 2×4×2048 float16 · dk 2×4×2048×64 float16 · do 2×4×2048×64 float16 · dq 2×4×2048×64 float16 · dv 2×4×2048×64 float16 · k 2×4×2048×64 float16 · q 2×4×2048×64 float16 · u 2×4×2048×64 float16 · v 2×4×2048×64 float16 · w 2×4×2048×64 float16 | 0.0002441 | guoyihua | 68.287 | 23.183% | -66.817 |
| `train-4k-bfloat16` | Au 2×4×4096×64 bfloat16 · Aw 2×4×4096×64 bfloat16 · S 2×4×65×64×64 float32 · beta 2×4×4096 bfloat16 · chunk_size=64 · dbeta 2×4×4096 bfloat16 · dk 2×4×4096×64 bfloat16 · do 2×4×4096×64 bfloat16 · dq 2×4×4096×64 bfloat16 · dv 2×4×4096×64 bfloat16 · k 2×4×4096×64 bfloat16 · q 2×4×4096×64 bfloat16 · u 2×4×4096×64 bfloat16 · v 2×4×4096×64 bfloat16 · w 2×4×4096×64 bfloat16 | 0.001953 | guoyihua | 121.329 | 26.029% | -63.971 |
| `train-4k-float16` | Au 2×4×4096×64 float16 · Aw 2×4×4096×64 float16 · S 2×4×65×64×64 float32 · beta 2×4×4096 float16 · chunk_size=64 · dbeta 2×4×4096 float16 · dk 2×4×4096×64 float16 · do 2×4×4096×64 float16 · dq 2×4×4096×64 float16 · dv 2×4×4096×64 float16 · k 2×4×4096×64 float16 · q 2×4×4096×64 float16 · u 2×4×4096×64 float16 · v 2×4×4096×64 float16 · w 2×4×4096×64 float16 | 0.0004883 | guoyihua | 122.291 | 25.824% | -64.176 |
| `train-8k-bfloat16` | Au 2×4×8192×64 bfloat16 · Aw 2×4×8192×64 bfloat16 · S 2×4×129×64×64 float32 · beta 2×4×8192 bfloat16 · chunk_size=64 · dbeta 2×4×8192 bfloat16 · dk 2×4×8192×64 bfloat16 · do 2×4×8192×64 bfloat16 · dq 2×4×8192×64 bfloat16 · dv 2×4×8192×64 bfloat16 · k 2×4×8192×64 bfloat16 · q 2×4×8192×64 bfloat16 · u 2×4×8192×64 bfloat16 · v 2×4×8192×64 bfloat16 · w 2×4×8192×64 bfloat16 | 0.001953 | guoyihua | 236.183 | 26.707% | -63.293 |
| `train-8k-float16` | Au 2×4×8192×64 float16 · Aw 2×4×8192×64 float16 · S 2×4×129×64×64 float32 · beta 2×4×8192 float16 · chunk_size=64 · dbeta 2×4×8192 float16 · dk 2×4×8192×64 float16 · do 2×4×8192×64 float16 · dq 2×4×8192×64 float16 · dv 2×4×8192×64 float16 · k 2×4×8192×64 float16 · q 2×4×8192×64 float16 · u 2×4×8192×64 float16 · v 2×4×8192×64 float16 · w 2×4×8192×64 float16 | 0.0002441 | guoyihua | 232.306 | 27.153% | -62.847 |

## 提交者的分析与经验

### 优化原理

DeltaNetChunkBwdOp 是 DeltaNet chunked 反向算子，包含 state gradient 递推、WY 表示、前后向矩阵乘和逐块链式合并。当前候选为最终收口生产快照，包含 `deltanet_bwd.py`、`deltanet_bwd_dual.py`、`deltanet_bwd_split.py`、`deltanet_bwd_wide.py`、`deltanet_bwd_fused.py`、`deltanet_forward.py` 和 `deltanet_prepare.py`；64×64 路径做了 S1/S2/S3 优化（B 预取、单 VF 合并、DVN3 等），128×128 wide 路径做了 MD 迁入 S1、MD+K@dS、扁平写回，反向递推段仍存在逐块串行同步链。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 9 个官方用例：9/9 正确，最大绝对误差 ≤ 0.001953；平均 **MBU 24.677%**（目标 90%，差 65.323 个百分点），MFU 7.627%。代表值：`train-2k-float16` 68.29 µs / MBU 23.18%，`train-4k-float16` 122.29 µs / 25.82%，`train-8k-float16` 232.31 µs / 27.15%，`train-16k-float16` 440.66 µs / 28.61%，`deltanet-1.3b-train-bfloat16` 61.30 µs / 15.51%。

### 局限与回退

递推段逐块串行同步链与三段硬边界使带宽利用率仍低；本次计时未锁频、宿主机独占未核实。此前误用旧版 `deltanet_bwd_dual/split/wide` 且缺少 `deltanet_bwd_fused.py`，测得平均 MBU 14.461%；替换为最终生产文件后复测为 24.677%。历史轮次未完成 GPU-vs-NPU 持平对比；Sprint A 的 S2 unroll 等回退尝试未纳入当前候选。

### 下一步

等待维护者按 `ascend950-profiler-locked-v1` 复测 9 例。优化上继续针对 64×64 递推段同步链做流水/分段并行，或进一步处理 128×128 wide 路径；若 AscendNPU-IR 下没有更大杠杆，再与维护者确认是否转 OpenTileIR。
