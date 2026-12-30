# GQADenseWithLSEFwdOp

[项目进度](../README.md) · [提交材料 6add425d](https://github.com/Teeeio/advanced_compiler_agent/tree/6add425db408c573ff18d207237a6eaa063a6b3a/operators/GQADenseWithLSEFwdOp/submission) · 2026-12-29

[![GQADenseWithLSEFwdOp · MFU 与用例覆盖](../versions/GQADenseWithLSEFwdOp/6add425db408c573ff18d207237a6eaa063a6b3a.svg)](../versions/GQADenseWithLSEFwdOp/6add425db408c573ff18d207237a6eaa063a6b3a.svg)

**自动摘录**　本轮　12-17 最终版 c42dada6（gqa_lse.py）：显式 L0A/L0B 单 tile Cube… · 下一步　在官方环境验证 6 例（先 llama-8b-short-bfloat16…

**已合入 team** · 提交材料审核通过。本次审核未进行服务器复验，正式验收另行确认。

**S1 迁移 · 待复验** · 负责人 duanyingjun · AscendNPU-IR

**本轮未实测**　共 6 例待验证，尚无正确性或性能结论。

**下一步**　在官方环境验证 6 例（先 llama-8b-short-bfloat16、llama-70b-long-bfloat16），并按 3/15/1 GiB 协议计时；若仍以 short 为短板且距 80% 远则按计划转 OpenTileIR。

**提交说明**　12-17 最终版 c42dada6（gqa_lse.py）：显式 L0A/L0B 单 tile Cube kernel、两遍 SIMD softmax、vci/vcmps 轻量 causal mask、vsstb 直写 NZ。历史开发口径 6 例 MFU events 49.95%、加权 56.95%、MBU 19.01%（旧峰值 299.27 TOp/s）；short 26.9–29.1%、long/70b/mha 60.1–62.1%。尚未按新规范复测。

## 逐例记录

开发记录用例内取平均耗时，完整版本按官方用例等权平均 MFU。分组仅供定位问题。差值为实测减目标，单位为百分点。验收与复测另取预热后至少三次的中位数。

### 通用场景 · 共 1 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-70b-long-bfloat16` | is_causal=True · k 1×2048×8×128 bfloat16 · lse 1×64×2048 float32 · o 1×2048×64×128 bfloat16 · q 1×2048×64×128 bfloat16 · v 1×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |

### Llama 8B · 共 5 例 · 暂无性能实测

| 官方用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `llama-8b-long-bfloat16` | is_causal=True · k 2×2048×8×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-float16` | is_causal=True · k 2×2048×8×128 float16 · lse 2×32×2048 float32 · o 2×2048×32×128 float16 · q 2×2048×32×128 float16 · v 2×2048×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-long-mha-bfloat16` | is_causal=True · k 2×2048×32×128 bfloat16 · lse 2×32×2048 float32 · o 2×2048×32×128 bfloat16 · q 2×2048×32×128 bfloat16 · v 2×2048×32×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-bfloat16` | is_causal=True · k 4×512×8×128 bfloat16 · lse 4×32×512 float32 · o 4×512×32×128 bfloat16 · q 4×512×32×128 bfloat16 · v 4×512×8×128 bfloat16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |
| `llama-8b-short-float16` | is_causal=True · k 4×512×8×128 float16 · lse 4×32×512 float32 · o 4×512×32×128 float16 · q 4×512×32×128 float16 · v 4×512×8×128 float16 · window_size_left=-1 · window_size_right=-1 | — | 未提交 | — | — | — |

## 提交者的分析与经验

### 优化原理

`GQADenseWithLSEFwdOp` 是 dense GQA prefill 并输出每行 LSE（6 例，D=128，causal，BSHD）。最终版 `c42dada6` 为 128-key 单 tile Cube kernel：QK/PV 使用显式 L0A/L0B 操作数（`qk_a/qk_b`、`pv_a/pv_b` 各 32 KB）避开 `ascend_gemm_l1` 模板单 sub-K 的 L0 串行锁，使 MTE1 与 MAC 重叠；Q 的 L1→L0A 拷贝提到任务级；两遍 SIMD softmax（unmasked 路径 pass1 只取 raw 行最大、pass2 缩放+exp，不回写 `sc`），概率用 `vsstb` 直写 compact NZ；首 PV 直接 `dual_copy` 到 `acc` 跳过清零与首轮 `vmadd`；causal mask 用 `vci` lane ramp + `vcmps(idx, vis, "lt")` 替代每行 `update_mask`；`group>=4` 时 `per_block=4`；头主序行打包、两级 Cube/向量软件流水、整块跳过等前序优化保留。

### 实测结果

历史开发口径（`benchmarks.Runner` 先校验后计时，旧峰值 299.27 TOp/s，卡 2，12-17 最终版 c42dada6）：6 例平均 MFU **49.95%**、加权 56.95%、MBU 19.01%；逐例 `llama-8b-short-float16` 26.94%、`llama-8b-short-bfloat16` 29.15%、`llama-8b-long-float16` 60.32%、`llama-8b-long-bfloat16` 61.10%、`llama-70b-long-bfloat16` 62.14%、`llama-8b-long-mha-bfloat16` 60.06%。对照：12-16 版平均 41.4%；显式 L0 A/B vs `516ece56` short 1.120–1.121×、long 1.163–1.164×、70b 1.149×、mha 1.147×；12-17b mask 改动 short 1.07×、long 1.03×、mha 1.02×。正确性 6/6 verified，与 516ece56 输出逐位一致（o/lse max diff 0）。

### 局限与回退

- short 用例仅 26.9–29.1% MFU，是平均被拉低的主因（causal masked tile 与小块 launch 开销）；long/70b/mha 约 60–62%，受 SIMD softmax 与跨核同步限制。
- 已否决并移除 256-key 成对 KV 块路径（显式 L0 单 tile 全例更快）；双 L0C、3 槽流水、unroll2 等均实测无收益或回退。
- 本算子是 11 个算子里 AI 最高的 compute-bound 算子之一，但 28 核样片实测 matmul 上限约 85.5%，6 例平均到 80% 仍困难；未按新 3/15/1 GiB 协议复测，不能申报 S4。

### 下一步

先用官方 runner 验证 6 例并计时 `llama-8b-short-bfloat16` 与 `llama-70b-long-bfloat16`；后续若继续 AscendNPU-IR，优先用 `T.Stage`/跨核流水重写优化 short 与小 M（<1% 碎项不值得）；否则切入 OpenTileIR。

---

本提交为 S1（仅代码候选，未附本轮官方协议实测）。以上历史数据仅用于版本选择与追溯。
