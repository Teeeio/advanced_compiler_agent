# SharedExpertMLPFwdOp — Stage 4 Round 13: 配置筛查 + Stock 小改候选（全部否决，无采纳）

**Task dir** `examples/shared_expert_mlp_perf13` · **基线 = 交付件** `_baseline_r11.py` = `cand_silu.py`
sha256 `11d5443d55a622348cf51be69758192b27ac2110ad35ccf0d77b45224ba4f7c6`。
**结论：本轮所有配置与候选均未通过采纳标准；交付件保持 `11d5443d…`，MBU 4 例均值 88.474% 不变。**

---

## R13.1 Stock 自动 Mix 探针（作用域拆分尝试）

- 尝试用“作用域拆分”绕过 Round 12 的 assign_core 冲突：
  `if bid >= 0: T.ascend_cross_core_set_flag(2,"PIPE_MTE3",15)` + Phase2 `if bid < 27: T.ascend_cross_core_wait_flag(2,"PIPE_M",15)`。
- 结果仍 **Fatal**：`flag 15 resolves to both Vector and Cube cores; all matching calls must run on the same core`
  —— 作用域拆分不能让同一 flag 的 AIV set / AIC wait 分核，stock 自动 Mix 全局屏障仍被堵死（与 Round 12 结论一致）。

## R13.2 L2Cache PMU（A/ACT 并非 100% 命中 L2）

| kernel | aic_read_hit_rate 均值 | raw_hit_ratio (close+far hits / total) |
|---|---:|---:|
| glm45-t32 gate_up (24 blk) | 18.8% | 31.8% |
| glm45-t32 down (27 blk) | 13.8% | 20.6% |
| ds-v3-t32-bf16 gate_up (26 blk) | 15.8% | 27.6% |
| ds-v3-t32-bf16 down (28 blk) | 10.7% | 16.8% |
| kimi-t2-t1 gate_up (28 blk) | 0.2% | 0.4% |

- 结论：decode 的 A/ACT 重读只有部分命中 L2（读命中率 11–19%），**不是 100% 命中**，重复读会形成真实 miss；
  与 Round 12 Memory PMU 的“MTE2 实读比声明多 11–20%”互相印证。

## R13.3 配置筛查（`--config`，2 rep，cand_silu）

| workload | 配置 | T_op (µs) | 判定 |
|---|---|---:|---|
| glm45-t32 | base | 36.912（gate 23.724 / down 13.188） | — |
| | `down_bk=192, down_ns=3` | 37.072 | 无收益 |
| | `down_bk=192, down_ns=4` | 37.140 | 无收益 |
| | `down_bk=256, down_ns=4` | 36.931（down 12.892） | 差 ~0.02 µs / 噪声 |
| ds-v3-t32-bf16 | base | 63.010（41.873 / 21.137） | — |
| | `gu_bk=256, gu_ns=4` | 62.910 | 噪声带 |
| | `down_bk=256, down_ns=3` | 63.743 | 更慢 |
| | `down_bk=128, down_ns=4` | 62.708 | 单轮差 0.30 µs，落在噪声带，保守否决 |
| | `down_bk=128, down_ns=5` | 62.869 | 噪声带 |
| | `down_bk=128, down_ns=6` | 62.988 | 噪声带 |
| kimi-k2-t1 | base | 519.513（340.81 / 2.81 / 175.89） | — |
| | `down_bk=256, down_ns=3` | 521.114 | 更慢 |
| | `down_bk=128, down_ns=4` | 518.617 | 噪声带（silu 3.04） |
| | `down_bk=128, down_ns=5` | 520.549 | 更慢 |
| | `down_bk=128, down_ns=6` | 518.888 | 噪声带 |
| | `gu_bk=256, gu_ns=2` | 520.031 | 无收益 |

## R13.4 候选小改实测（含 3×2 rep 交替 A/B）

1. **`cand_silupipe`（tpb==1 去双缓冲）— 否决**：kimi-t1 silu kernel 3.075 vs base 2.870 µs，T_op 519.754 vs 518.748（更慢）。
2. **`cand_static`（gemm_nt + gate_up_tail 满块/尾块静态宽度分支）— 否决**：
   t32-bf16 T_op 63.511 vs base 63.060；其中 gate_up_tail 42.666 vs 41.722（**+0.94 µs 更慢**）——分支放在了 `T.Pipelined` 循环内破坏流水。
3. **`cand_static_down`（仅 gemm_nt 静态宽度） glm45 交替 A/B（3 轮×2 rep）— 否决**：
   base 36.467 `[35.877, 36.174, 36.409, 36.524, 36.674, 37.316]` → cand 36.349 `[35.923, 36.154, 36.265, 36.432, 36.594, 37.317]`
   （**−0.32% 噪声内**；down kernel 12.758 → 12.742 无变化）。
4. **`cand_unroll`（gate_up exact epilogue 16 行显式展开）— 否决**：A/B 36.467 → 36.673（+0.57% 更慢）。
5. **`cand_nohint`（decode 关 WBH_FV）— 否决**：
   glm45 A/B 36.467 → 36.236（−0.63%，但仅改了 down store hint 而 down 12.758→12.824 反而慢，差值来自 gate_up 噪声）；
   t32-bf16 筛查 63.499 vs 63.060（更慢）。

## R13.5 结论

- 本轮无采纳；交付件保持 `11d5443d…`，MBU 受限 4 例平均 **88.474%**
  （t1 95.721 / t32-bf16 87.624 / t32-fp16 88.346 / glm45 82.204）；全 6 例 MFU 36.874% / MBU 68.448%。
- 结论验证了 Round 11/12 的判断：decode 的剩余差距来自 MTE2 有效带宽 + A/ACT 重读（非 100% L2 命中）+ 双 kernel
  fill/drain，`bk/ns/hint/epilogue 展开/静态分支` 全部在噪声带或无收益；Stock 自动 Mix 全局屏障被 assign_core 堵死。
- 未做：compute 2 例（t512/t4096）的 S 维拆分尾波（纯 stock，可提升 MFU 但不影响 4 例 MBU 均值）。
