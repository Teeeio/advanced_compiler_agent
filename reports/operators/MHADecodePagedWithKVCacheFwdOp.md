# MHADecodePagedWithKVCacheFwdOp

[项目进度](../README.md) · [提交材料 257a67fc](https://github.com/Teeeio/advanced_compiler_agent/tree/257a67fc914fa553ca5ae4c40565ae478055d5fb/operators/MHADecodePagedWithKVCacheFwdOp/submission) · 2026-12-29

[![MHADecodePagedWithKVCacheFwdOp · MBU 与用例覆盖](../versions/MHADecodePagedWithKVCacheFwdOp/257a67fc914fa553ca5ae4c40565ae478055d5fb.svg)](../versions/MHADecodePagedWithKVCacheFwdOp/257a67fc914fa553ca5ae4c40565ae478055d5fb.svg)

**自动摘录**　本轮　S3 性能优化（开发口径）：7/7 正确且已测，max_abs_err ≤ 1.22e-4；平均 MBU… · 下一步　保持 v9 实现并记录小用例启动/波次地板与 b16 贴带宽墙瓶颈；后续评估切分+汇总跨核融合与形状特化…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S3 性能优化 · 推进中** · 负责人 guoyihua · AscendNPU-IR

**本轮验证**　共 7 例，正确性通过 7 例。

**平均 MBU 40.877%**，距 90% 目标还差 49.123 个百分点。

已测 7 例中，1 例的 MBU 达到 90%。最低的两例依次为 `serving-kv512-float16`（14.624%）、`speculative-decode-float16`（19.698%）。

**下一步**　保持 v9 实现并记录小用例启动/波次地板与 b16 贴带宽墙瓶颈；后续评估切分+汇总跨核融合与形状特化，等待正式锁频协议复测。

**提交说明**　S3 性能优化（开发口径）：7/7 正确且已测，max_abs_err ≤ 1.22e-4；平均 MBU 40.877%、MFU 0.144%，距 MBU 90% 目标差 49.123 个百分点。提交 v9 最终生产 mha_paged_decode.py（md5 b1937bc3）。

[本路线历史最佳 40.877%](https://github.com/Teeeio/advanced_compiler_agent/commit/257a67fc914fa553ca5ae4c40565ae478055d5fb)

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MBU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 性能已测 7/7 · MBU 40.877%

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MBU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `opt-1.3b-b1-float16` | block_table 1×16 int32 · is_causal=False · k 2048×32×64 float16 · o 1×1×32×64 float16 · page_size=128 · q 1×1×32×64 float16 · real_seqlen_kv 1 int32 · v 2048×32×64 float16 | 3.815e-06 | guoyihua | 15.402 | 68.115% | -21.885 |
| `opt-1.3b-b16-float16` | block_table 16×16 int32 · is_causal=False · k 32768×32×64 float16 · o 16×1×32×64 float16 · page_size=128 · q 16×1×32×64 float16 · real_seqlen_kv 16 int32 · v 32768×32×64 float16 | 6.104e-05 | guoyihua | 172.872 | 97.098% | +7.098 |
| `serving-b2-float16` | block_table 2×4 int32 · is_causal=False · k 1024×8×64 float16 · o 2×1×8×64 float16 · page_size=256 · q 2×1×8×64 float16 · real_seqlen_kv 2 int32 · v 1024×8×64 float16 | 6.104e-05 | guoyihua | 5.919 | 22.189% | -67.811 |
| `serving-kv1k-float16` | block_table 1×4 int32 · is_causal=False · k 1024×8×64 float16 · o 1×1×8×64 float16 · page_size=256 · q 1×1×8×64 float16 · real_seqlen_kv 1 int32 · v 1024×8×64 float16 | 0.0001221 | guoyihua | 6.208 | 21.134% | -68.866 |
| `serving-kv512-float16` | block_table 1×2 int32 · is_causal=False · k 512×8×64 float16 · o 1×1×8×64 float16 · page_size=256 · q 1×1×8×64 float16 · real_seqlen_kv 1 int32 · v 512×8×64 float16 | 0.0001221 | guoyihua | 4.490 | 14.624% | -75.376 |
| `serving-p128-float16` | block_table 1×4 int32 · is_causal=False · k 512×16×128 float16 · o 1×1×16×128 float16 · page_size=128 · q 1×1×16×128 float16 · real_seqlen_kv 1 int32 · v 512×16×128 float16 | 0.0001221 | guoyihua | 6.069 | 43.281% | -46.719 |
| `speculative-decode-float16` | block_table 2×4 int32 · is_causal=True · k 1024×8×64 float16 · o 2×4×8×64 float16 · page_size=256 · q 2×4×8×64 float16 · real_seqlen_kv 2 int32 · v 1024×8×64 float16 | 0.0001221 | guoyihua | 6.706 | 19.698% | -70.302 |

## 提交者的分析与经验

### 优化原理

MHADecodePagedWithKVCacheFwdOp 是分页 KV cache 的多头注意力 decode 算子。当前候选使用 v9 最终生产快照 `mha_paged_decode.py`（md5 `b1937bc37200d7926108abd5b67143ed`，6190 行）；最终版本相对初始基线（md5 `95ed0903…`）累计做了 Cube MixedKernel 融合、小形状 Cube 路径、b16 同步消除与 Stream-K 等优化。

### 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 7 个官方用例：7/7 正确，最大绝对误差 ≤ 1.22e-4；平均 **MBU 40.877%**（目标 90%，差 49.123 个百分点），MFU 0.144%。逐例：`serving-p128-float16` 6.07 µs / MBU 43.28%，`serving-b2-float16` 5.92 µs / 22.19%，`serving-kv1k-float16` 6.21 µs / 21.13%，`serving-kv512-float16` 4.49 µs / 14.62%，`speculative-decode-float16` 6.71 µs / 19.70%，`opt-1.3b-b1-float16` 15.40 µs / 68.12%，`opt-1.3b-b16-float16` 172.87 µs / 97.10%。

### 局限与回退

b16 大用例已达 97.10% MBU，接近 1.6 TB/s 带宽墙；其余 6 个小用例耗时 4.5～15.4 µs，受 kernel 启动与波次地板限制，拉低等权算术平均。本次计时未锁频、宿主机独占未核实；此前使用初始基线 `95ed0903` 测得平均 MBU 24.68%，已替换为 v9 最终生产文件并复测。v10 版本依赖新 `tileops._kernels` 架构，未纳入当前标准基线。

### 下一步

等待维护者按 `ascend950-profiler-locked-v1` 复测 7 例。优化上优先处理小用例“切分+汇总”跨核融合、b1 Stream-K 化及形状级特化；b16 已贴带宽墙，不再作为主要优化对象。
