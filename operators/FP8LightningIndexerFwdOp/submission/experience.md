## 优化原理

`FP8LightningIndexerFwdOp`（18 例）计算 index_q/index_k 的 ReLU 点积加权分数，按 `cu_seqlen_ks/ke` 有效区间输出。C18 版为当前最优完整实现：按 head 归约做 FP8 点积（`tl.dot`/Cube 路径）后经 SIMD 做 relu、加权求和与区间掩码（`vsel`/`vci` 生成位置掩码），减少对 logits 张量的完整写回与中间搬运；`clean_logits` 控制无效区填 `-inf` 还是保留空输出；按 seq/keys 分块持久化网格匹配 28 Cube 核。v3_fill16k 变体尝试把 key scale 提到 head 归约后相乘、并在 kernel 尾部写 `-inf` 填充以去掉 `torch.full`，但只在 4–6 个用例上做过 profiler 抽样，且大输出用例变慢，未形成完整证据。

## 实测结果

历史开发口径（`baseline_summary.json`，profiler 设备时间，旧口径按 FP8 峰值 756.94 TF 计 MFU；18 例）：C18 逐例 MFU 算术均值 **44.33%**（聚合 ΣFLOPs/Σt **59.44%**，与旧交付 MANIFEST 一致），MBU 聚合 11.27%；若改用新仓固定 `mfu_peak=378.4704e12` 复算，MFU 百分比约为上述数值的一半（flops 定义不变，需官方计时后重算）；同输入基线移植版逐例均值 7.20%（聚合 10.09%），提升约 5.9×（聚合总时延 332.06→56.36 ms）。强项：`index-q2048-ctx16384-float8_e4m3fn` 67.73%、`index-q2048-ctx8192` 65.74%、`index-q4096-ctx4096` 58.14%；弱项：`chunk-prefill-bfloat16` 1.42%、`short-prefill-bfloat16` 11.31%、`context-chunk-bfloat16` 23.78%（点积占比低或输出/有效区间开销主导）。v3_fill16k 抽样：`index-q2048-ctx131072` 9.36→8.15–8.20 ms、`index-q2048-ctx4096` 0.227→0.205 ms，但 `chunk-prefill-kscale` 0.744→0.85–0.93 ms、`chunk-prefill-bfloat16` 0.820→1.05–1.09 ms，证据不完整未采用。

## 局限与回退

- chunk-prefill 系列基准低下，18 例等权均值远低于 90%；且旧交付 MANIFEST 的 59.44% 是聚合口径，按新规则等权平均为 44.33%，需在官方逐例计时下重新评估。
- 新仓现有 `fp8_lightning_indexer.py` 与旧交付 `kernel/optimized.py` 均与本 C18 文件逐字节一致（sha256 `61b7e060aacc9018…`），不存在版本升级；v3_fill16k 保留为未采纳实验，回退到 C18。
- 尚未按新 3/15/1 GiB 协议与 Python 3.12.9/CANN 9.2 环境复测；catalog 原登记 owner=liqianrui。

## 下一步

用官方 runner 对 `index-q2048-ctx4096-float8_e4m3fn`、`chunk-prefill-bfloat16` 等 18 例做 `--verify-only` 与 3/15/1 GiB 计时；若要继续提均值，优先优化 chunk-prefill 系列（当前 1.4% MFU）并补全 v3 方案在全部 18 例上的对照证据。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
