## 优化原理

`SSDChunkScanFwdOp` 为 Mamba-2 SSD chunk scan forward（4 例 prefill）。12-08 版 `chunks.py` 的主要改动：① 用 `T.MixedKernel` 把 weight、intra-block、history、combine 三个 contraction 融合为一个混合内核，intra 与 history 各用 `(128,64) f32` L0C 累加器，两个 `T.dual_copy(unit_flag_ctrl=3)` 按 M 维拆给 2 个 AIV，epilogue 直接 `out = acc + exp(dA_row)·acc_h` 写最终 `(b,c,t,h,p)` 布局，省掉两个 1.07 GB 中间量的写读、combine 与两次 kernel 发射；② 其余为 chunk 切分/布局与权重预处理优化，4 例输出 maxdiff 2.98e-8。

## 实测结果

历史开发口径（旧峰值 299.27 TOp/s / 1.586 TB/s，bench5 复刻脚本，卡 2，12-08）：4 例平均 MFU events **8.653%** / cont **8.894%**，MBU events **26.481%** / cont **27.223%**；对照库内 2026-11-26 实现 events 1.058% / cont 1.118% MFU、MBU 3.24%/3.42%，提升 8.18×/7.96×，同进程交错 A/B 几何平均 **8.02×**。代表用例 `mamba2-1p3b-float16` events 37.447→5.467 ms（6.85×，MFU 8.40%），`mamba2-780m-float16` 2.156→0.248 ms（8.69×，8.67%）。正确性 pytest 48 passed，manifest 4/4 verified。manifest 算术强度 61.4–62.1 FLOP/B，roofline 上限 32.5–32.9%，当前约为上限 26.5%。

## 局限与回退

- roofline 上限仅约 32–33%，90% 物理不可达；当前约为上限四分之一，剩余受 64/128-token 小 GEMM、逐元素 exp 与 2.9 TB/s 带宽限制。
- 已实测否决多条继续融合/去 cast 路线，边际收益 ≤5%；保留库内原实现作对照基线。
- 尚未按新 3/15/1 GiB 协议与 Python 3.12.9/CANN 9.2 门槛复测（旧报告环境是 torch 2.10.0 / TileLang 0.1.16）。

## 下一步

用官方 runner 在合规环境验证 4 例并计时 `mamba2-780m-bfloat16`、`mamba2-1p3b-float16`；新口径确认后若继续优化优先 softmax 表达重写或放入 OpenTileIR 评估。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
