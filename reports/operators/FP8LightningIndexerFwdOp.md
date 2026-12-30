# FP8LightningIndexerFwdOp

[项目进度](../README.md) · [提交材料 ee1a0dfc](https://github.com/Teeeio/advanced_compiler_agent/tree/ee1a0dfc524c3a470d7697940401f5a74883dea1/operators/FP8LightningIndexerFwdOp/submission) · 2026-12-29

[![FP8LightningIndexerFwdOp · MFU 与用例覆盖](../versions/FP8LightningIndexerFwdOp/ee1a0dfc524c3a470d7697940401f5a74883dea1.svg)](../versions/FP8LightningIndexerFwdOp/ee1a0dfc524c3a470d7697940401f5a74883dea1.svg)

**自动摘录**　本轮　v3_fill16k 变体仅测部分用例且大 case 回退，不替换 · 下一步　在官方环境验证 18 例（先 index-q2048-ctx4096-float8_e4m3fn…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 18 例待验证，尚无正确性或性能结论。

**下一步**　在官方环境验证 18 例（先 index-q2048-ctx4096-float8_e4m3fn、chunk-prefill-bfloat16）并按 3/15/1 GiB 计时；C18 已是当前最优完整版本，后续按 S3 提交或由原登记人续调。

**提交说明**　C18 版 fp8_lightning_indexer（本地 c18.py 与旧交付 optimized.py、新仓现有文件逐字节相同，哈希 61b7e0…）。历史开发口径 18 例逐例 MFU 算术均值 44.33%、聚合(ΣFLOPs/Σt) 59.44%，基线仅 7.20%；v3_fill16k 变体仅测部分用例且大 case 回退，不替换。catalog 原登记 liqianrui；尚未按新规范复测。

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 17 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `chunk-prefill-bfloat16` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 bfloat16 · index_q 1×8192×32×64 bfloat16 · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | — | 未提交 | — | — | — |
| `chunk-prefill-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 float8_e4m3fn · index_q 1×8192×32×64 float8_e4m3fn · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | — | 未提交 | — | — | — |
| `chunk-prefill-kscale-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 8192 int32 · cu_seqlen_ks 8192 int32 · index_k 1×32768×1×64 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×8192×32×64 float8_e4m3fn · logits 1×8192×32768×1 float32 · weights 8192×32 float32 | — | 未提交 | — | — | — |
| `context-chunk-bfloat16` | clean_logits=True · cu_seqlen_ke 3072 int32 · cu_seqlen_ks 3072 int32 · index_k 1×8192×1×64 bfloat16 · index_q 1×3072×32×64 bfloat16 · logits 1×3072×8192×1 float32 · weights 3072×32 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx131072-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×131072×1×128 float8_e4m3fn · index_k_scale 1×131072×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×131072×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx16384-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×16384×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx32768-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×32768×1×128 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×32768×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx4096-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×4096×1×128 float8_e4m3fn · index_k_scale 1×4096×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×4096×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx65536-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×65536×1×128 float8_e4m3fn · index_k_scale 1×65536×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×65536×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q2048-ctx8192-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×8192×1×128 float8_e4m3fn · index_k_scale 1×8192×1 float32 · index_q 1×2048×64×128 float8_e4m3fn · logits 1×2048×8192×1 float32 · weights 2048×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx131072-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×131072×1×128 float8_e4m3fn · index_k_scale 1×131072×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×131072×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx16384-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×16384×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx32768-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×32768×1×128 float8_e4m3fn · index_k_scale 1×32768×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×32768×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx4096-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×4096×1×128 float8_e4m3fn · index_k_scale 1×4096×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×4096×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx65536-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×65536×1×128 float8_e4m3fn · index_k_scale 1×65536×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×65536×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `index-q4096-ctx8192-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 4096 int32 · cu_seqlen_ks 4096 int32 · index_k 1×8192×1×128 float8_e4m3fn · index_k_scale 1×8192×1 float32 · index_q 1×4096×64×128 float8_e4m3fn · logits 1×4096×8192×1 float32 · weights 4096×64 float32 | — | 未提交 | — | — | — |
| `short-prefill-bfloat16` | clean_logits=True · cu_seqlen_ke 2048 int32 · cu_seqlen_ks 2048 int32 · index_k 1×2048×1×64 bfloat16 · index_q 1×2048×32×64 bfloat16 · logits 1×2048×2048×1 float32 · weights 2048×32 float32 | — | 未提交 | — | — | — |

### DeepSeek-V3.2 · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `ds-v32-decode-b1-float8_e4m3fn` | clean_logits=True · cu_seqlen_ke 1 int32 · cu_seqlen_ks 1 int32 · index_k 1×16384×1×128 float8_e4m3fn · index_k_scale 1×16384×1 float32 · index_q 1×1×64×128 float8_e4m3fn · logits 1×1×16384×1 float32 · weights 1×64 float32 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`FP8LightningIndexerFwdOp`（18 例）计算 index_q/index_k 的 ReLU 点积加权分数，按 `cu_seqlen_ks/ke` 有效区间输出。C18 版为当前最优完整实现：按 head 归约做 FP8 点积（`tl.dot`/Cube 路径）后经 SIMD 做 relu、加权求和与区间掩码（`vsel`/`vci` 生成位置掩码），减少对 logits 张量的完整写回与中间搬运；`clean_logits` 控制无效区填 `-inf` 还是保留空输出；按 seq/keys 分块持久化网格匹配 28 Cube 核。v3_fill16k 变体尝试把 key scale 提到 head 归约后相乘、并在 kernel 尾部写 `-inf` 填充以去掉 `torch.full`，但只在 4–6 个用例上做过 profiler 抽样，且大输出用例变慢，未形成完整证据。

### 实测结果

历史开发口径（`baseline_summary.json`，profiler 设备时间，旧口径按 FP8 峰值 756.94 TF 计 MFU；18 例）：C18 逐例 MFU 算术均值 **44.33%**（聚合 ΣFLOPs/Σt **59.44%**，与旧交付 MANIFEST 一致），MBU 聚合 11.27%；若改用新仓固定 `mfu_peak=378.4704e12` 复算，MFU 百分比约为上述数值的一半（flops 定义不变，需官方计时后重算）；同输入基线移植版逐例均值 7.20%（聚合 10.09%），提升约 5.9×（聚合总时延 332.06→56.36 ms）。强项：`index-q2048-ctx16384-float8_e4m3fn` 67.73%、`index-q2048-ctx8192` 65.74%、`index-q4096-ctx4096` 58.14%；弱项：`chunk-prefill-bfloat16` 1.42%、`short-prefill-bfloat16` 11.31%、`context-chunk-bfloat16` 23.78%（点积占比低或输出/有效区间开销主导）。v3_fill16k 抽样：`index-q2048-ctx131072` 9.36→8.15–8.20 ms、`index-q2048-ctx4096` 0.227→0.205 ms，但 `chunk-prefill-kscale` 0.744→0.85–0.93 ms、`chunk-prefill-bfloat16` 0.820→1.05–1.09 ms，证据不完整未采用。

### 局限与回退

- chunk-prefill 系列基准低下，18 例等权均值远低于 90%；且旧交付 MANIFEST 的 59.44% 是聚合口径，按新规则等权平均为 44.33%，需在官方逐例计时下重新评估。
- 新仓现有 `fp8_lightning_indexer.py` 与旧交付 `kernel/optimized.py` 均与本 C18 文件逐字节一致（sha256 `61b7e060aacc9018…`），不存在版本升级；v3_fill16k 保留为未采纳实验，回退到 C18。
- 尚未按新 3/15/1 GiB 协议与 Python 3.12.9/CANN 9.2 环境复测；catalog 原登记 owner=liqianrui。

### 下一步

用官方 runner 对 `index-q2048-ctx4096-float8_e4m3fn`、`chunk-prefill-bfloat16` 等 18 例做 `--verify-only` 与 3/15/1 GiB 计时；若要继续提均值，优先优化 chunk-prefill 系列（当前 1.4% MFU）并补全 v3 方案在全部 18 例上的对照证据。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
