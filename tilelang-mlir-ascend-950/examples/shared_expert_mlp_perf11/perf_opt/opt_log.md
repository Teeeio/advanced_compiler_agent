# SharedExpertMLPFwdOp — Stage 4 Round 11: PMU + 三档消融 + `silu_mul` 单波修复（采纳）

**Task dir** `examples/shared_expert_mlp_perf11` · **baseline** `_baseline_r10.py` = `cand_k2.py`
sha256 `430e39c6720ae645b18aeead5292ace9485cb7e77ff525245a8706fc8e46f092` ·
**交付件** `perf_opt/SharedExpertMLPFwdOp.py` sha256 `11d5443d55a622348cf51be69758192b27ac2110ad35ccf0d77b45224ba4f7c6`
（= `cand_silu.py`）。

---

## R11.1 PMU：glm45/t32 全部是 AIC MTE2 瓶颈（pipe 指标均值/max，来自 raw PipeUtilization）

| kernel | aic_mte2_ratio | mte2_active_bw | cube | mte1 | scalar | fixpipe | aiv_vec / aiv_mte3 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| ds-v3-t32-bf16 gate_up (26 blk tail) | **0.962 / .974** | 66.4 GB/s | 0.138 | 0.238 | 0.027 | 0.003 | 0.003 / 0.007 | MTE2 96% 忙，仅 3.8% 空闲（~1.6 µs ramp/drain） |
| ds-v3-t32-fp16 gate_up | **0.970 / .979** | 95.3–96.1 GB/s（16块版） | 0.209 | 0.414 | 0.046 | 0.003 | 0.003 / 0.004 | 同上 |
| ds-v3-t32-bf16 down (28 blk) | **0.944 / .955** | 58–62 GB/s | 0.127 | 0.193 | 0.036 | 0.014 | — | MTE2 94.5% 忙，~1.2 µs 空闲 |
| glm45-t32 gate_up (24 blk) | **0.934–0.940** | 74–75 GB/s | 0.143 | 0.258 | 0.039 | 0.004 | 0.004 / 0.009 | MTE2 94% 忙，~1.4 µs 空闲 |
| glm45-t32 down (27 blk) | **0.909–0.919** | 60–61 GB/s | 0.122 | 0.205 | 0.057–0.08 | 0.024 | — | MTE2 91% 忙 + scalar 5–8% |

→ 每个 kernel 的 1.2–1.6 µs 空闲是流水 fill/drain（加少量 scalar），其余时间是 MTE2 饱和；
**实测 MTE2-active 有效带宽 ≈ 1.45 TB/s**（不是名义 1.6），epilogue 的 aiv_vec 仅 0.3–0.4%，不构成暴露成本。

## R11.2 三档剥离消融（同会话 2 rep，gate_up 单 kernel）

| 档 | ds-v3-t32-bf16 | glm45-t32 | 说明 |
|---|---:|---:|---|
| ① 纯拷贝（无 gemm，dma） | 50.164 | 33.296 | **无效档**：无 MTE1 consumer 时 MTE2/MTE1 同步退化、比 full 还慢 → 不能当 HBM 屋顶 |
| ② GEMM + fixpipe RAW（去掉 epilogue） | **42.084** | **23.111** | 有效的“无 epilogue”对照 |
| ③ 当前生产（full，含 dual_copy+SimdVF+ACT写回） | **41.960** | **23.718** | 与 ② 对比即 epilogue 暴露成本 |

- **ds-v3-t32**：full 41.960 vs gemm_fix 42.084 → **epilogue 暴露 ≈0（完全被流水掩盖）**；41.96µs 就是 MTE2 极限
  （PMU 96.2% 忙 × 1.45TB/s）；此前猜的“3.9µs 藏 epilogue”不成立。
- **glm45-t32**：full 23.718 vs gemm_fix 23.111 → **epilogue 暴露 ≈0.61 µs（2.6%）**；剩余是 MTE2 93.8% 忙 + fill/drain。

## R11.3 `kimi-k2-t1` 两个 stock 小测

1. **`_build_silu_mul` 的单波 bn 修复（采纳）**：原固定 `bn=256`，N=18432 → nt=72 blocks 跑在 56 AIV 上（2 波：56+16）。
   新规则：取最小 VL 倍数 `bn` 使 `mt * ceil(N/bn) <= VECTOR_CORES` 且 UB 不超预算；kimi-t1 → **bn=384，48 blocks 单波**
   （glm45-t1 等小形状自动选更小 bn）。
   - silu 单 kernel：3.72 → **2.91 µs**（−22%，−0.81 µs；3 轮 2 rep 中位）。
   - 交替 A/B（3 轮×2 rep，6 样本中位，`cand_k2` vs `cand_silu`）：518.883 → **517.618 µs**（**−0.24%**）；
     样本 base `[518.42, 518.67, 518.87, 518.90, 520.51, 521.77]` / cand `[516.70, 517.57, 517.57, 517.67, 517.87, 519.67]`。
   - MBU：95.488% → **95.721%**；精度 `--level all` `[PRECISION_PASS]`（29.1 s）。
2. **`down_bk=384, down_ns=2`（否决）**：T_op 520.826 vs 519.909（down 177.12 vs 176.05）→ 更慢。

**round11 快照汇总**：全 6 例算术平均 MFU 36.874% / MBU **68.448%**；MBU 受限 4 例平均 **88.474%**
（t1 95.721 / t32-bf16 87.624 / t32-fp16 88.346 / glm45 82.204）；compute 2 例平均 MFU 93.131%；主 case 94.615%。

## R11.4 关于 ScopedMix 的策略回答（本轮未走路线 1）

- 当前验收/交付口径（stock `venv-ascend950`、自包含交付）**不允许把本地 `tilelang-built-install` 的 ScopedMix 补丁作为交付依赖**：
  stock 0.1.15 没有 `ScopedMixExtractCube/Stitch`，交付件若 import 会直接失败。
- 若要把路线 1（Mega-Kernel 2-Half 流水 / L1 复用 / 去 RAW）做成正式优化，需先把 `scoped_mix.cc` 补丁
  合入正式工具链并重新验收；在此之前 stock 路线（PMU+消融）已确认：t32/glm45 的剩余差距是 MTE2 有效带宽
  （1.45 TB/s）与 3–8% fill/drain，不是 epilogue；要再破 90% 只能靠跨 kernel 合并/重叠（需该补丁或改数值路径）。

## R11.5 回滚与限制

- 回滚：`430e39c6…`（`_baseline_r10.py` / `kernel/history_version/SharedExpertMLPFwdOp_pre_silu_bn.py`）。
- 限制：本地无锁频 `msopprof` 口径；冻结 `perf.json`/`MANIFEST.yaml` 未覆盖。
