## 优化原理

MHADecodePagedWithKVCacheFwdOp 是分页 KV cache 的多头注意力 decode 算子。当前候选使用 v9 最终生产快照 `mha_paged_decode.py`（md5 `b1937bc37200d7926108abd5b67143ed`，6190 行）；最终版本相对初始基线（md5 `95ed0903…`）累计做了 Cube MixedKernel 融合、小形状 Cube 路径、b16 同步消除与 Stream-K 等优化。

## 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 7 个官方用例：7/7 正确，最大绝对误差 ≤ 1.22e-4；平均 **MBU 40.877%**（目标 90%，差 49.123 个百分点），MFU 0.144%。逐例：`serving-p128-float16` 6.07 µs / MBU 43.28%，`serving-b2-float16` 5.92 µs / 22.19%，`serving-kv1k-float16` 6.21 µs / 21.13%，`serving-kv512-float16` 4.49 µs / 14.62%，`speculative-decode-float16` 6.71 µs / 19.70%，`opt-1.3b-b1-float16` 15.40 µs / 68.12%，`opt-1.3b-b16-float16` 172.87 µs / 97.10%。

## 局限与回退

b16 大用例已达 97.10% MBU，接近 1.6 TB/s 带宽墙；其余 6 个小用例耗时 4.5～15.4 µs，受 kernel 启动与波次地板限制，拉低等权算术平均。本次计时未锁频、宿主机独占未核实；此前使用初始基线 `95ed0903` 测得平均 MBU 24.68%，已替换为 v9 最终生产文件并复测。v10 版本依赖新 `tileops._kernels` 架构，未纳入当前标准基线。

## 下一步

等待维护者按 `ascend950-profiler-locked-v1` 复测 7 例。优化上优先处理小用例“切分+汇总”跨核融合、b1 Stream-K 化及形状级特化；b16 已贴带宽墙，不再作为主要优化对象。
