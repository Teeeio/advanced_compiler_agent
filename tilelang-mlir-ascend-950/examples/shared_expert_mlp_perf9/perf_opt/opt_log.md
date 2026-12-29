# SharedExpertMLPFwdOp — Stage 4 Round 9: 90% MBU 冲刺摸底（无采纳；交付件保持 round 8 `430e39c6…`）

**Task dir** `examples/shared_expert_mlp_perf9` · **基线 = 交付件** `_baseline_r8.py` = `cand_k2.py`
sha256 `430e39c6720ae645b18aeead5292ace9485cb7e77ff525245a8706fc8e46f092`。
本轮为「专家 Round 9 突击指令」的完整实测：mode=0 跨核屏障探查、down/权重提示配置筛查、双宽度 28 块 gate_up、M=1 融合评估。
**结论：无新候选达到采纳标准；交付件与 MBU 4 例均值 88.354% 保持不变**，全部负结果留档。

---

## R9.1 mode=0 全局跨核屏障探查（5 分钟探核弹）— ✅ 可用（AIV-only）

- TileLang 接口 `T.ascend_cross_core_set_flag(0, "PIPE_MTE3", 14)` / `T.ascend_cross_core_wait_flag(0, "PIPE_S", 14)`；
  codegen `GetCrossCoreSyncScope(0)="inter"` → `asc_sync_inter_arrive/wait`；
  CANN `asc_sync_inter_arrive` → `ffts_cross_core_sync(pipe, mode=0x00, flag_id)`，wait → `wait_flag_dev(flag_id)`。
- CANN `dav_3510/kernel_operator_sync_impl.h` 的 `SyncAllImpl` 证实：AIV-only 全局屏障正是
  `ffts_cross_core_sync(triggerPipe, GetffstMsg(0x0, SYNC_AIV_ONLY_ALL=14)) + wait_flag_dev(PIPE_S, 14)`；
  MIX（AIC+AIV）的全局屏障是两级：AIV→AIC 用 intra-block flag `12/13`，AIC 之间用 mode0 flag `11`，再由 AIC 唤醒 AIV。
- 本机最小实测：
  - 编译：`mode0_compile_test.py` → COMPILE_OK，生成 `__vector__ barrier_kernel`，源码含
    `asc_sync_inter_arrive(PIPE_MTE3, 14); asc_sync_inter_wait(PIPE_S, 14);`
  - 运行：`mode0_run_test.py`（4 blocks：各写 VAL[bid]，屏障，再读 VAL[(bid+1)%4] 写 OUT）→ **`MODE0_BARRIER_PASS`**（20 轮）。
- 评估：AIV-only 全局屏障可直接用；但本算子的 gate_up/down 都需要 Cube（T.gemm），MIX mega-kernel 需要
  **两级屏障（intra flag 12/13 + inter AIC flag 11）+ 两阶段混合调度**，属于新 kernel 结构工程，
  本轮未实现（`cand_k3` 未触及）。这是后续冲破 glm45 82.2% 的主要方向。

## R9.2 双宽度非均匀 28 块 gate_up（`cand_k3.py`）— ❌ 实测变慢，否决

实现：`_decode_gu_2w` 生成两宽度精确覆盖 28 块（t32 `16×80 + 12×64`；glm45 `12×64 + 16×48`），
新增 `_gemm_nt_gate_up_2w_program`（动态宽度 `T.if_then_else` + `an` 裁剪 + 掩码 epilogue + 静态宽度写回分支）。
精度 `--level all` → `[PRECISION_PASS]`（16.4 s）。

| workload | round8 (1w) | cand_k3 (2w 28 块) | gate_up 2w | 结论 |
|---|---:|---:|---:|---|
| ds-v3-t32-bf16 | 63.480 | **68.035** | 46.036（1w 41.7） | 变慢 |
| ds-v3-t32-fp16 | 62.961 | **66.210** | 45.310 | 变慢 |
| glm45-t32 | 36.374 | **38.159** | 25.322（1w 23.8） | 变慢 |

- **原因**：并行 makespan = **最长块**的时间，不是总字节/总核数。`16×80+12×64` 里仍有 16 个 width-80 块，
  单块字节与 round8 的 26×80 相同（2.29 MB），最大块关键路径没变；新增 12 个 width-64 块反而提前空闲，
  再叠加动态宽度 `if_then_else`/动态 extent copy 开销 → 更慢。glm45 `12×64+16×48` 同理（width-64 块仍在）。
- 结论：**均匀 26×80（round8）已是 16 倍数约束下该形状的最优**；继续加块只能靠非 16 倍数宽度（违反后端
  `N % FRAC_N(16)==0`）或 split-K（改数值路径/累加顺序）。

## R9.3 配置筛查（`--config`，2 rep，cand_k2）— ❌ 全部无收益

| workload | 配置 | T_op (µs) | 相对基线 | 判定 |
|---|---|---:|---:|---|
| kimi-k2-t1 | base | 520.465 | — | — |
| | `down_ns=2` | 520.391 | −0.01% | 噪声 |
| | `down_bk=256,down_ns=2` | 520.721 | +0.05% | 噪声 |
| | `down_bn=128,down_bk=512,down_ns=2` | 525.469 | +0.96% | 变差 |
| | `down_bn=128,down_bk=256,down_ns=2` | 522.679 | +0.43% | 变差 |
| | `down_bn=128,down_bk=512` | 521.880 | +0.27% | 变差 |
| | `down_bn=128` | 525.547 | +0.98% | 变差 |
| ds-v3-t32-bf16 | base | 63.853 | — | — |
| | `down_bn=128,down_bk=512,down_ns=2` | 65.405 | +2.4% | 变差 |
| | `down_bn=128,down_bk=256,down_ns=3` | 63.581 | −0.43% | 噪声带（样本 63.57–63.59 vs base 63.68–64.03，单轮不一致） |
| | `down_bn=128,down_bk=512,down_ns=3` | 67.271 | +5.4% | 变差 |
| | `down_ns=2` | 63.515 | −0.53% | 交替 A/B 未确认（样本 62.87–64.16） |
| | `gu_bk=448` | 64.544 | +1.1% | 变差 |
| glm45-t32 | base | 36.374 | — | — |
| | `down_ns=2` | 36.733 | +0.99% | 变差 |

## R9.4 权重 `NOTALLOC_KEEP` 复核（`cand_wload2.py`，仅 `mt==1`，含 tail/exact/down 三处）— ❌ 噪声内，不采纳

交替 A/B（3 轮×2 rep，6 样本中位，`cand_k2` vs `cand_wload2`）：

| workload | base | cand_wload2 | Δ | 结论 |
|---|---:|---:|---:|---|
| glm45-t32 | 36.304 | 36.175 | −0.36% | 噪声内（样本重叠） |
| ds-v3-t32-bf16 | 62.906 | 62.854 | −0.08% | 噪声内 |
| ds-v3-t32-fp16 | 62.814 | 62.511 | −0.48% | 边缘噪声内 |

与 round6 同类实测（t32-bf16 −1.32% 但 fp16/glm45/t1 无变化）一致：权读 `NOTALLOC_KEEP` 对本算子不稳定，否决。

## R9.5 M=1 融合 `silu_mul`（kimi-k2-t1）— 仅分析，未实现

- 可行性：`silu_mul` 3.7 µs；可通过内部 `act` 以 16 行 pad（`[16,S]`）+ down 以 m=16 运行 + 返回 `out[:1]`
  复用融合 gate_up（需给融合程序加 `m_in=1 / m_out=16` 的 M-tail 变体，A copy 只取第 0 行，epilogue 全行写内部 act）。
- 预期：kimi-t1 520.2→~516.5 µs（MBU 95.24→~95.9%），4 例均值仅 +0.2pt；因本轮已确认 90% 主要缺口在 glm45/t32 的
  核数与 launch/ramp 上限，本项留作后续独立候选，未在本轮实现。

## R9.6 结论与限制

- 本轮无采纳；交付件保持 `430e39c6…`（round8），MBU 受限 4 例平均 **88.354%**（t1 95.241 / t32-bf16 87.624 /
  t32-fp16 88.346 / glm45 82.204），全 6 例算术平均 MFU 36.874% / MBU 68.368%。
- 专家预测的「28 块 90.3%+」未兑现：均匀/双宽度 28 块不降低最大块宽度；t32 的 1.41 TB/s 是短 kernel
  (42+21 µs) 的实测可持续带宽（单核 ~54 GB/s），glm45 亦同。
- 真正剩余杠杆：MIX mega-kernel（mode=0 AIV 屏障已验证可用，需搭两级 AIC/AIV 屏障与两阶段混合 kernel）；
  或改数值路径（split-K）——不在本轮范围。
