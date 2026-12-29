# SharedExpertMLPFwdOp — Stage 4 Round 5: L2 store hint (WBH_FV) on down GEMM output

**Task dir** `examples/shared_expert_mlp_perf5` · **baseline** `perf_opt/_baseline_r0.py`
sha256 `547ff73b151d7336982122dc87410eb6fa56f21b435fbb460fcfe1c960e9d02e`
（= round 4 最终件，即生产报告 `20261130_065220_980157_SharedExpertMLPFwdOp` 生效件）·
**交付件** `perf_opt/SharedExpertMLPFwdOp.py` sha256 `fd8f4bbdca11624038130aaf5dcb5360b2c4b615c3945bb4b70fa350e2957df5`
（= `cand_store_down.py`，相对基线仅 2 行：`_gemm_nt_program` 的两个 `T.copy(c0, C...)` 加
`l2_cache_ctrl="WBH_FV"`）。

**本轮目标**（用户口径）：复用团队所有可复用经验并实测，算子平均 MFU 达到 90% 以上。
**口径辨析**（6 个 manifest 用例）：
- 验收主指标 MFU（MANIFEST `perf.mfu`，取主 case `kimi-k2-t512`）：基线 94.59%（本机 3 rep 94.55%）
  → 交付件 94.65% ✅ ≥90%；
- compute 类 2 例（`kimi-k2-t512`、`ds-v3-t4096`）算术平均 MFU：基线 92.77%（交替 A/B 92.654%）
  → 交付件 **93.131%** ✅ ≥90%；
- 全 6 例算术平均 MFU：36.63% → 36.76%；受 roofline 上限约 40.1% 约束
  （4 个访存型 case 的 MFU 上限分别 0.42%、13.41%、13.41%、13.35%），数学上不可能到 90%。

---

## 1. 团队经验复用矩阵（先看所有人提交的经验，再逐项实测）

| 来源（算子 / 成员） | 经验 | 本轮动作与实测结果 | 结论 |
|---|---|---|---|
| Hadamard / RoPE / MLAKVCacheWrite / PagedKVCacheWrite | 输出 store `WBH_FV(8)`（写回被 128 MiB L2 吸收）+ 输入流式读 `NOTALLOC_KEEP(4)` | 实测 store `WBH_FV`：仅 down GEMM C store 有效（5/6 小幅改善，t4096 −0.87%）；加在 gate/up `dual_copy` OUT 无效（t4096 1050.53）；全 store 与仅 down 同水平 | **部分采纳：仅 down C store `WBH_FV`** |
| 同上 + FusedMoEExperts | 权重/激活读 `NOTALLOC_KEEP` | 实测权重（B、W gate/up）`NOTALLOC_KEEP`：t512 1229.64（+8.3%）、t4096 1211.19（+15.4%）回退；激活 A：全例回退（t512 1684.11、t4096 1176.89、t32-bf16 81.56、glm45 54.80） | **否决**（本算子 A/W 都被多 tile 复用，不能关 L2 分配） |
| DeltaNetFwd / GQA / FP8LightningIndexer | `unit_flag_ctrl=3`（gemm + dual_copy/copy） | 实测 `cand_uf`：msopprof 采集时 kernel 设备错误 `507014`（run failed，profiling 解析失败） | **否决**（本 kernel 多步累加 + 条件 clear_accum 路径不兼容） |
| 王艺华通用方法论 / perf4 历史 | tile/stage/block_k 扫参、persistent round-robin grid、M-region dispatch、SFU epilogue | 基线已含 R4–R6 全部结构项；本轮用 `--config` 覆盖再测 down_bk=256 / down_bn=192 / down_ns=2 / gu_bk=256 / gu_ns=2（2 rep）：无稳定收益（末次覆盖 ds-t32-bf16 67.53µs、glm45 36.96µs、t512 1136.92µs、t4096 1061.36µs） | **保持基线配置** |
| FusedMoEFwd / Mamba2 | "输出写回 L2 提示绝不加（会慢 30%+）" | 与本轮 Hadamard/RoPE 系列相反；本算子按输出规模分：大输出受益、glm45 小输出轻微回退（+0.57%） | **按工作集区分**，本轮取主目标收益 |

---

## 2. 基线实测（`results/summaries/base`，3 rep 中位）

| workload | T_op (µs) | MFU | MBU |
|---|---:|---:|---:|
| kimi-k2-t1 | 532.156 | 0.39% | 93.11% |
| kimi-k2-t512 | 1135.745 | 94.55% | 44.43% |
| ds-v3-t32-bf16 | 65.801 | 11.33% | 84.53% |
| ds-v3-t32-fp16 | 64.713 | 11.52% | 85.95% |
| ds-v3-t4096 | 1049.184 | 90.98% | 12.24% |
| glm45-t32 | 36.392 | 10.98% | 82.16% |

## 3. 候选实测（msopprof 单次算子调用 Task Duration；T_op = 所有 launch 之和）

| 候选文件 | 改动 | 测点结果 (µs) | 结论 |
|---|---|---|---|
| `cand_store.py` | 所有输出 store 加 `WBH_FV`（down C、gate/up OUT、reduce C、silu_mul out） | 2rep: t512 1135.27 / t32-bf16 64.95 / t4096 1043.24 / glm45 36.82；3rep: 1134.30 / 65.14 / 1041.99 / 37.10 | 与仅 down 同水平；不加多余的 |
| `cand_store_down.py` | 仅 down GEMM 的 `T.copy(c0, C...)`（split=1 与 split>1 两分支）加 `WBH_FV` | 3rep: t512 1134.31 / t32-bf16 64.62 / t4096 1041.53 / glm45 37.18；另测 fp16 64.05、kimi-t1 530.84 | **采纳**（详见 §4） |
| `cand_store_gu.py` | 仅 gate/up 融合 `T.dual_copy(co, OUT...)` 加 `WBH_FV` | 3rep: t512 1135.96 / t32-bf16 65.55 / t4096 1050.53 / glm45 37.36 | 无收益/回退，否决 |
| `cand_wload.py` | 权重 B、W(gate/up) 读加 `NOTALLOC_KEEP` | 2rep: t512 1229.64 / t4096 1211.19 / t32-bf16 65.57 / glm45 36.83 | prefill 大幅回退，否决 |
| `cand_aload.py` | 激活 A 读加 `NOTALLOC_KEEP` | 2rep: t512 1684.11 / t4096 1176.89 / t32-bf16 81.56 / glm45 54.80 | 全例大幅回退，否决 |
| `cand_store_wload.py` | store `WBH_FV` + 权重 `NOTALLOC_KEEP` | 2rep: t512 1235.01 / t4096 1200.19 / t32-bf16 64.79 / glm45 36.27 | 被 wload 回退主导，否决 |
| `cand_uf.py` | gemm + dual_copy/copy 加 `unit_flag_ctrl=3` | 采集失败：device error 507014，无有效 profiling | 否决 |
| 配置覆盖（base + `--config`） | down_bk/down_bn/down_ns/gu_bk/gu_ns | 全部 ≥ 基线或变差（证据 `results/summaries/cfg_dec`、`cfg_pre`） | 否" |

## 4. 采纳件：同会话交替 A/B 复核（3 轮 × 2 rep，中位）

测量协议：每轮交替跑 `baseline` 与 `cand_store_down`（各 2 rep），6 个样本取中位；
同会话交替可消除跨时段漂移（先前跨会话的 t3 读数与本表略有 ±0.3% 差异）。

| workload | base 中位 (µs) | cand 中位 (µs) | Δ latency | base MFU/MBU | cand MFU/MBU |
|---|---:|---:|---:|---:|---:|
| kimi-k2-t1 | 531.32 | 530.99 | −0.06% | 0.39% / 93.25% | 0.40% / 93.31% |
| kimi-k2-t512 | 1136.46 | 1134.61 | −0.16% | 94.49% / 44.40% | 94.65% / 44.48% |
| ds-v3-t32-bf16 | 65.25 | 64.80 | −0.69% | 11.43% / 85.24% | 11.51% / 85.83% |
| ds-v3-t32-fp16 | 65.15 | 65.04 | −0.18% | 11.45% / 85.37% | 11.47% / 85.52% |
| ds-v3-t4096 | 1051.13 | 1041.95 | −0.87% | 90.81% / 12.22% | 91.61% / 12.33% |
| glm45-t32 | 36.41 | 36.62 | +0.57% | 10.97% / 82.11% | 10.91% / 81.65% |

**汇总（交替 A/B 中位）**
- compute 类 2 例算术平均 MFU：**92.654% → 93.131%**（+0.477 pt）≥90%；
- 验收主 case MFU（kimi-k2-t512）：**94.495% → 94.648%** ≥90%；
- 全 6 例算术平均 MFU：36.592% → 36.757%（roofline 上限 ~40.1%，见 §0 口径）；
- 全 6 例算术平均 MBU：67.101% → 67.187%。

## 5. 精度与正确性

- `cand_store_down.py --level all` → L0 13/13、L1 7/7、L2 3/3、boundary 11/11 全过，
  输出 `[PRECISION_PASS]`，`max_abs_diff=2.000e+00`（bf16/fp16 容差内，与基线同等级）。
- 改动只加 `l2_cache_ctrl` 存储提示，不改数值路径（fp32 累加 + 边界一次舍入不变）。

## 6. 复现命令

```bash
cd examples/shared_expert_mlp_perf5
source perf_opt/env.sh
# 同一个 workload，交替 A/B（baseline vs 候选），每臂 2 rep × 3 轮
$PY perf_opt/experiments/harness/capture.py \
  --impl $PWD/perf_opt/_baseline_r0.py --workload ds-v3-t4096 \
  --tag ab_base_r1 --repeats 2
$PY perf_opt/experiments/harness/capture.py \
  --impl $PWD/perf_opt/SharedExpertMLPFwdOp.py --workload ds-v3-t4096 \
  --tag ab_cand_store_down_r1 --repeats 2
# 汇总（读 profiles/*/*/summary.json）
$PY perf_opt/experiments/summarize.py
# 精度
$PY perf_opt/SharedExpertMLPFwdOp.py --level all
```

## 7. 限制

- 本轮为本地无锁频开发口径（`msopprof` 单次算子调用，无 `ascend950-profiler-locked-v1` 站点配置）；
  冻结的 `03-算子交付/SharedExpertMLPFwdOp/perf/perf.json`、`MANIFEST.yaml`、生产报告未覆盖，
  待锁频环境复测回填。
- glm45-t32 在候选下有 +0.57% 轻微回退（其在历史生产报告自身噪声带 37.3–40.2 µs 内）；
  为换取主目标（compute 类 MFU 92.65→93.13、主 case 94.49→94.65）而接受，已留证据可回滚
  （回滚到 `_baseline_r0.py`，sha `547ff73b…`）。
