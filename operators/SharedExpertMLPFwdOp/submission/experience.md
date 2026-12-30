## 优化原理

[原 PR #125](https://github.com/Teeeio/advanced_compiler_agent/pull/125) 中，xiaolv-667 按 token 数区分单 token、解码和预填充。解码时让下投影和 gate/up 的 N 方向分块尽量在一轮内完成，末块不足时加掩码。对 `kimi-k2-t1-bfloat16`，R11 在 UB 容量允许的范围内按向量长度递增列块宽度，直到所有 SiLU 乘法块能在一轮内完成。每块由 256 列增至 384 列，72 个块降为 48 个，56 个向量核一轮即可完成。

## 实测结果

以下均为原作者的历史开发记录。本次只迁移代码与测试入口，未在新环境上卡。旧记录用 CANN 9.2.1、TileLang 0.1.15、未锁频的 msopprof 单次调用 Task Duration。R11 只对 Kimi K2 单 token 用例交替测量 3 轮、每轮 2 次，取中位数。其他 5 例沿用 R8 快照。

| 官方用例 ID | T × H × S | 旧记录来源 | 耗时（μs） | MBU | MFU |
|---|---|---|---:|---:|---:|
| `kimi-k2-t1-bfloat16` | 1 × 7168 × 18432 | R11 | 517.618 | 95.721% | 0.405% |
| `ds-v3-t32-bfloat16` | 32 × 7168 × 2048 | R8 | 63.480 | 87.624% | 11.748% |
| `ds-v3-t32-float16` | 32 × 7168 × 2048 | R8 | 62.961 | 88.346% | 11.845% |
| `glm45-t32-bfloat16` | 32 × 5120 × 1536 | R8 | 36.374 | 82.204% | 10.984% |
| `kimi-k2-t512-bfloat16` | 512 × 7168 × 18432 | R8 | 1135.010 | 44.460% | 94.615% |
| `ds-v3-t4096-bfloat16` | 4096 × 7168 × 2048 | R8 | 1041.563 | 12.332% | 91.648% |

上表前四例为访存组，平均 MBU **88.474%**。后两例为计算组，[原报告](https://github.com/xiaolv-667/advanced_compiler_agent/blob/ef57153f655712fd1d58fb8b7179278de51837c2/03-算子交付/SharedExpertMLPFwdOp/perf/local_20261229/mfu_two_cases.json) 记载平均 MFU **93.131%**。[原始快照](https://github.com/xiaolv-667/advanced_compiler_agent/blob/ef57153f655712fd1d58fb8b7179278de51837c2/03-算子交付/SharedExpertMLPFwdOp/perf/local_20261228/round11_silu_bn.json) 六例平均 MBU **68.448%**。这些数据来自两个版本，不参与本轮计分。

## 局限与回退

单 token 用例的 SiLU 内核从约 3.72 μs 降至 2.91 μs，整算子中位数只从 518.883 μs 降至 517.618 μs，降幅约 0.24%。原作者观察到解码读搬运繁忙，移除尾部计算的对照在 GLM-4.5 只减少约 0.61 μs。R12、R13 的跨核同步和分块实验未采纳，保留 R11。[逐轮记录及回退依据](https://github.com/xiaolv-667/advanced_compiler_agent/blob/ef57153f655712fd1d58fb8b7179278de51837c2/03-算子交付/SharedExpertMLPFwdOp/perf/opt_log.md)。

## 下一步

先用官方 Verify 核实六例，重点确认门控激活的中间舍入误差。按新仓统一计时协议同卡对照内置实现与 R11，保留两组原始采样。当前清单按六例等权平均 MBU ≥ 90% 判定。若拟对计算受限的两例单独使用 MFU，先提交口径评审。
