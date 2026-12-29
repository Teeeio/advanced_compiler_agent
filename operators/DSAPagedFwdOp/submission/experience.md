## 优化原理

DSAPagedFwdOp 是带分页 KV cache 的 DSA 稀疏注意力前向算子。当前 v21 候选包含 `dsa_cube.py` 与 `dsa_paged.py`，采用 28 个 Cube 核的宏批调度与活跃块跳过，但取数/softmax 向量段与 QK/PV 矩阵段仍基本串行，非矩阵时间无法与矩阵计算重叠。

## 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 3 个官方用例：3/3 正确，最大绝对误差约 0.001953；按团队口径平均 **MFU 23.622%**（目标 50%，差 26.378 个百分点），平均 MBU 18.105% 作为参考。逐例：`ds-v32-32k` 331.68 µs / MFU 29.21%，`ds-v32-mtp-128k` 156.94 µs / MFU 30.86%，`ds-v32-tp2-1k` 224.70 µs / MFU 10.80%。

## 局限与回退

当前仓库 `scripts/stages/catalog.json` 仍把 DSAPagedFwdOp 登记为 MBU/90%，与团队说明的 MFU/50% 不一致，需要维护者确认并更新规则；本提交按 MFU 50% 分析并保留 MBU 参考。本次未锁频、宿主机独占未核实；32k 用例中随机行 gather 与 s23 128 MiB Vals 读形成访存瓶颈，tp2 小用例受固定启动/小矩阵效率限制。历史 P2 K2 Stream-K + Combine 因额外流量净负已回退，未纳入当前候选。

## 下一步

等待维护者同步 DSAPagedFwdOp 的 MFU/50% 口径，并在独占、锁频的 950PR 上按 `ascend950-profiler-locked-v1` 复测 3 例。优化上继续探索只读 kv_cache、不增加全局中间流量的 K/V 驻留或跨 kernel 融合；先以 `ds-v32-tp2-1k` 的低 MFU 为突破口，确认收益后再扩展。
