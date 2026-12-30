# DSAPagedFwdOp

[项目进度](../README.md) · [提交材料 d8f3e8ad](https://github.com/Teeeio/advanced_compiler_agent/tree/d8f3e8ad8e3228d38ee82a6959f9fb0ac5e2b705/operators/DSAPagedFwdOp/submission) · 2026-12-29

[![DSAPagedFwdOp · MBU 与用例覆盖](../versions/DSAPagedFwdOp/d8f3e8ad8e3228d38ee82a6959f9fb0ac5e2b705.svg)](../versions/DSAPagedFwdOp/d8f3e8ad8e3228d38ee82a6959f9fb0ac5e2b705.svg)

**自动摘录**　本轮　S3 性能优化（开发口径）：3/3 正确且已测，max_abs_err 约 0.001953；按团队口径平均… · 下一步　保持 v21 实现并记录非矩阵段与矩阵段串行瓶颈；后续在非矩阵/矩阵重叠与 K/V 驻留上继续优化…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 guoyihua · AscendNPU-IR

**本轮验证**　共 3 例，正确性通过 3 例。

**平均 MBU 18.105%**，距 90% 目标还差 71.895 个百分点。

已测 3 例中，0 例的 MBU 达到 90%。最低的两例依次为 `ds-v32-tp2-1k`（13.933%）、`ds-v32-32k`（19.690%）。

**下一步**　保持 v21 实现并记录非矩阵段与矩阵段串行瓶颈；后续在非矩阵/矩阵重叠与 K/V 驻留上继续优化，等待维护者同步 MFU/50% 口径并按正式锁频协议复测。

**提交说明**　S3 性能优化（开发口径）：3/3 正确且已测，max_abs_err 约 0.001953；按团队口径平均 MFU 23.622%，目标 50%，差 26.378 个百分点，MBU 18.105% 作为参考。仓库 catalog 当前仍登记 MBU/90%，待维护者确认更新。

[本路线历史最佳 18.105%](https://github.com/Teeeio/advanced_compiler_agent/commit/d8f3e8ad8e3228d38ee82a6959f9fb0ac5e2b705)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### DeepSeek-V3.2 · 性能已测 3/3 · MBU 18.105%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-32k` | block_table 64×512 int32 · cache_seqlens 64 int32 · indices 64×1×2048 int32 · kv_cache 32768×64×656 uint8 · lse 64×1×128 float32 · o 64×1×128×512 bfloat16 · q 64×1×128×576 bfloat16 | 0.001953 | guoyihua | 331.681 | 19.690% | -70.310 |
| `ds-v32-mtp-128k` | block_table 16×2048 int32 · cache_seqlens 16 int32 · indices 16×2×2048 int32 · kv_cache 32768×64×656 uint8 · lse 16×2×128 float32 · o 16×2×128×512 bfloat16 · q 16×2×128×576 bfloat16 | 0.001953 | guoyihua | 156.939 | 20.692% | -69.308 |
| `ds-v32-tp2-1k` | block_table 48×22 int32 · cache_seqlens 48 int32 · indices 48×1×2048 int32 · kv_cache 1056×64×656 uint8 · lse 48×1×64 float32 · o 48×1×64×512 bfloat16 · q 48×1×64×576 bfloat16 | 0.001953 | guoyihua | 224.701 | 13.933% | -76.067 |

## 提交者的分析与经验

### 优化原理

DSAPagedFwdOp 是带分页 KV cache 的 DSA 稀疏注意力前向算子。当前 v21 候选包含 `dsa_cube.py` 与 `dsa_paged.py`，采用 28 个 Cube 核的宏批调度与活跃块跳过，但取数/softmax 向量段与 QK/PV 矩阵段仍基本串行，非矩阵时间无法与矩阵计算重叠。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 3 个官方用例：3/3 正确，最大绝对误差约 0.001953；按团队口径平均 **MFU 23.622%**（目标 50%，差 26.378 个百分点），平均 MBU 18.105% 作为参考。逐例：`ds-v32-32k` 331.68 µs / MFU 29.21%，`ds-v32-mtp-128k` 156.94 µs / MFU 30.86%，`ds-v32-tp2-1k` 224.70 µs / MFU 10.80%。

### 局限与回退

当前仓库 `scripts/stages/catalog.json` 仍把 DSAPagedFwdOp 登记为 MBU/90%，与团队说明的 MFU/50% 不一致，需要维护者确认并更新规则；本提交按 MFU 50% 分析并保留 MBU 参考。本次未锁频、宿主机独占未核实；32k 用例中随机行 gather 与 s23 128 MiB Vals 读形成访存瓶颈，tp2 小用例受固定启动/小矩阵效率限制。历史 P2 K2 Stream-K + Combine 因额外流量净负已回退，未纳入当前候选。

### 下一步

等待维护者同步 DSAPagedFwdOp 的 MFU/50% 口径，并在独占、锁频的 950PR 上按 `ascend950-profiler-locked-v1` 复测 3 例。优化上继续探索只读 kv_cache、不增加全局中间流量的 K/V 驻留或跨 kernel 融合；先以 `ds-v32-tp2-1k` 的低 MFU 为突破口，确认收益后再扩展。
