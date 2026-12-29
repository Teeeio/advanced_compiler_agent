# RoPEFwdOp — Stage 4 round 11（7 例算术平均 MBU 目标）

**Task dir** `examples/rope_perf11` · **baseline** `perf_opt/RoPEFwdOp_baseline.py`
sha256 `9d97a054984161a6ab40645941a459d4a6da23c83640debed8d571ce470adc53`
（= round 10 交付件，即 `examples/rope_perf10/perf_opt/RoPEFwdOp.py`）·
**交付件** `perf_opt/RoPEFwdOp.py` sha256 `04a2cddb836dd61673f62a02a8471cc6b8f634e2e0752f0a26a8cdb3c18b0636`
（= `cand_final_v2.py`，逐字节一致）。

**本轮目标**：7 个 manifest case 的 **等权算术平均 MBU ≥ 90%**（round 10 只针对 phi-2 单例，未达；本轮按用户要求换成全部 7 例算术平均口径）。
**结果**：基线 68.428% → 交付件 **94.464%**（5 次重复中位；3 次重复口径 v2 = **95.050%**；仅 L2 提示单招 = **90.119%**）。

---

## 1. 测量口径（唯一）

- 工具：`msopprof` 单次算子调用 `Task Duration(us)`，驱动 `experiments/bench_one.py`（warm-up 在独立进程，capture 只含一次 launch），
  多 case 封装 `experiments/measure_all.py`（每 case `--reps N`，取样本中位）。
  不使用 NPU event / wall clock；未使用 msprof production report（容器内无锁频 `ascend950-profiler-locked-v1` 条件）。
- `declared_bytes` = manifest `rope_positions_roofline` 的字节项 = `2*(q_bytes + k_bytes) + tokens * position_itemsize`
  （位置 dtype：int64→8 B、int32→4 B；与 `perf/perf.json` 反推一致）。
- `MBU = declared_bytes / latency / 1.6e12 × 100%`；**汇总 = 7 个 manifest case 的算术平均**。
- 噪声：同一份代码 3–5 次样本的波动约 ±1–3%（phi 等 7 µs 小 case 最大 ±5%）；本轮所有结论均有 3–5 rep 实测。

## 2. 基线（交付快照 9d97a054 原样实测，3 rep 中位）

| workload | latency (µs) | MBU |
|---|---:|---:|
| llama3-8b-decode-b64-bfloat16 | 5.874 | 13.95% |
| llama3-8b-prefill-4k-bfloat16 | 58.016 | 90.41% |
| llama3-8b-prefill-4k-float16 | 58.005 | 90.42% |
| llama3-8b-b2-2k-float32 | 114.511 | 91.59% |
| gptj-6b-prefill-float16 | 45.182 | 92.85% |
| gptj-6b-decode-b32-float16 | 3.471 | 18.89% |
| phi-2-query-only-bfloat16 | 7.915 | 80.89% |
| **7 例算术平均 MBU** | — | **68.428%** |

## 3. 采纳的改动（交付件 04a2cddb）

| # | 改动 | 位置 | 依据（实测） |
|---|---|---|---|
| 1 | `T.copy` 输入 GM→UB 加 `l2_cache_ctrl="NOTALLOC_KEEP"` | `side` 宏 `T.copy(X[...], x_ub[...])` | 生成码 `asc_load_l2_cache_mode>(4)`（原 `(0)`） |
| 2 | `T.copy` 输出 UB→GM 加 `l2_cache_ctrl="WBH_FV"` | `side` 宏 `T.copy(x_ub[...], Y[...])` | 生成码 `asc_store_l2_cache_mode>(8)`（原 `(4)`，写回被 128 MiB L2 吸收） |
| 3 | `_STEP_PRE_SMALL` 16 → 4 | 16-bit NeoX decode 小调用（tokens<384） | decode-b64 5.818→3.930 µs（5 rep，MBU 14.09→20.85%） |
| 4 | `_BT_SHIFT` 6 → 3 | small-half NeoX（phi-2）子块行数 | phi 7.640→7.298 µs（5 rep，MBU 83.80→87.73%） |
| 5 | `_STEP_PRE` 24 → 32 | 16-bit NeoX prefill（tokens≥384） | prefill-4k bf16 42.160→41.650 µs（4 rep，MBU 124.41→125.93%） |
| 6 | `_STEP_WIDE` 32 → 16 | fp32 wide（b2-2k） | b2-2k fp32 71.573→70.546 µs（5 rep，MBU 146.53→148.67%） |

> 杠杆来源：L2 提示组合复用 `HadamardTransformFwdOp`（2026-12-22 round，WBH_FV + NOTALLOC_KEEP → 84→127/130%）、
> `MLAKVCacheWriteFwdOp`（MBU 87.67→112.83%）、`PagedKVCacheWriteFwdOp`（prefill 96.4→131.4%）的团队经验。

## 4. L2 提示 A/B 拆解（3 rep 中位，7 例算术平均 MBU）

| 版本 | 平均 MBU | 说明 |
|---|---:|---|
| baseline（无提示） | 68.428% | — |
| 仅 load `NOTALLOC_KEEP`（`cand_load_only.py`） | 68.707% | 单独几乎无收益 |
| 仅 store `WBH_FV`（`cand_store_only.py`） | 83.066% | prefill/b2-2k 明显改善，gptj-prefill 108.75% |
| **两者组合（`cand_l2.py`）** | **90.119%** | load 保护 write-back 吸收，组合才够 90% |

## 5. 逐项调参 A/B（真实跑了，回退即弃）

| 候选文件 | 改动 | 目标 workload | reps | 结果 | 结论 |
|---|---|---|---:|---|---|
| `cand_dec_small8.py` | `_STEP_PRE_SMALL`=8 | decode-b64 | 3 | 4.552 µs / 18.0% | 优于基线 5.888，但不及 4 |
| `cand_dec_small4.py` | `_STEP_PRE_SMALL`=4 | decode-b64 | 5 | 3.930 µs / 20.9% | **采纳** |
| `cand_dec3.py` | `_STEP_PRE_SMALL`=3 | decode-b64 | 5 | 4.163 µs / 19.7% | 慢于 4，弃 |
| `cand_dec2.py` | `_STEP_PRE_SMALL`=2 | decode-b64 | 5 | 5.841 µs / 14.0% | 回退，弃 |
| `cand_ilv_s4b2.py` | `_STEP_ILV`=4 | gptj-decode | 5 | 3.537 µs vs 3.447（基线） | 回退，弃 |
| `cand_ilv_s2b2.py` | `_STEP_ILV`=2 | gptj-decode | 3 | 3.499 µs / 18.7% | 回退，弃 |
| `cand_phi_bt9.py` | `_BT_SHIFT`=9 + budget/TILE | phi | 2 | 8.165 µs / 78.4% | 慢，弃 |
| `cand_phi_bt3.py` | `_BT_SHIFT`=3 | phi | 5 | 7.298 µs / 87.7% | **采纳** |
| `cand_phi_stages2.py` | `_NUM_STAGES`=2 | phi | 2 | 8.209 µs / 78.0% | 慢，弃 |
| `cand_pre_step32.py` | `_STEP_PRE`=32 | prefill-4k bf16 | 4 | 41.650 µs / 125.9% | **采纳** |
| `cand_pre_step16.py` | `_STEP_PRE`=16 | prefill-4k bf16 | 2 | 50.826 µs / 103.2% | 回退，弃 |
| `cand_pre_s40.py` | `_STEP_PRE`=40 | prefill-4k bf16 | — | 未初见收益 | 弃 |
| `cand_wide_step16.py` | `_STEP_WIDE`=16 | b2-2k fp32 | 5 | 70.546 µs / 148.7% | **采纳** |
| `cand_wide_step64.py` | `_STEP_WIDE`=64 | b2-2k fp32 | 2 | 78.911 µs / 132.9% | 回退，弃 |
| `cand_wide_stages2.py` | `_NUM_STAGES_WIDE`=2 | b2-2k fp32 | 2 | 70.583 µs（≈default 3） | 不单独采纳 |
| `cand_wide_s16_st2.py` | `_STEP_WIDE`=16 + stages2 | b2-2k fp32 | 5 | 72.274 µs / 145.1% | 不如 step16 单改 |
| `cand_ilvL8/16/24.py` | `_STEP_ILV_LARGE`=8/16/24 | gptj-prefill | 2 | 35.50/39.39/34.96 µs vs 34.29 | 均不及默认 12 |

每项改动对应的结果 JSON 在 `perf_opt/results/*.json`（`measure_all.py` 的 `--json` 产物）。

## 6. 最终交付件实测（5 rep 中位，`results/final_snapshot.json`）

| workload | latency (µs) | MBU | samples |
|---|---:|---:|---|
| llama3-8b-decode-b64-bfloat16 | 3.802 | 21.555% | 3.798/3.800/3.802/3.941/4.031 |
| llama3-8b-prefill-4k-bfloat16 | 41.100 | 127.614% | 40.984/41.072/41.100/41.271/42.028 |
| llama3-8b-prefill-4k-float16 | 40.716 | 128.817% | 40.309/40.558/40.716/41.809/42.812 |
| llama3-8b-b2-2k-float32 | 69.300 | 151.339% | 66.001/68.958/69.300/69.302/69.943 |
| gptj-6b-prefill-float16 | 33.608 | 124.831% | 31.349/33.364/33.608/35.826/36.661 |
| gptj-6b-decode-b32-float16 | 3.459 | 18.951% | 3.392/3.455/3.459/3.479/3.838 |
| phi-2-query-only-bfloat16 | 7.264 | 88.140% | 7.141/7.232/7.264/7.520/7.791 |
| **7 例算术平均 MBU** | — | **94.464%** | — |

组合过程：`cand_final_v1`（L2 + PRE_SMALL=4 + BT_SHIFT=3）3 rep 平均 **91.220%**；
`cand_final_v2`（再加 PRE=32 + WIDE=16）3 rep 平均 **95.050%**；`final_snapshot.json`（5 rep）**94.464%**。

**精度**：`cand_final_v2.py --level all` → L0 13/13、L1 7/7、L2 3/3、boundary 11/11，
`[PRECISION_PASS] max_diff=4.76837e-07`（与基线逐位一致；16-bit 用例 diff=0）。

## 7. 复现命令

```bash
cd examples/rope_perf11
source perf_opt/env.sh
# 全 7 case 测量（reps=5）
$PY perf_opt/experiments/measure_all.py \
  --module "$PWD/perf_opt/RoPEFwdOp.py" --reps 5 \
  --out-root /workspace/.tmp-rope-mbu/work/prof --tag final_snap \
  --json /tmp/rope_final.json
# 精度全等级
$PY perf_opt/RoPEFwdOp.py --level all
```

> `measure_all.py` 默认 `--metrics PipeUtilization`、`--workloads` 可传子集（逗号分隔）。
> 本轮实验工程当时位于 `/workspace/.tmp-rope-mbu/`（候选与结果已复制到 `perf_opt/` 和 `perf_opt/results/`）。

## 8. 未做 / 限制

- 未跑正式锁频 `ascend950-profiler-locked-v1` 生产报告（容器被 `/dev/davinci0` 状态与无站点 clock-config 限制）；
  `examples/TileOPs` 的冻结 `perf.json`/`MANIFEST.yaml` 保持 2026-12-01 记录。
- 逐 case 只有 4/7 单独 ≥90：两个 decode case 受 launch 地板（3.4–3.8 µs）限制，phi 88.14% 略低；
  算术平均达标签依赖 4 个访存 case 通过 `WBH_FV` 写吸收让名义 MBU 达到 125–151%（与团队 MBU 口径一致）。

## 9. 本轮可复用经验（Value points）

| ID | 结论 | 证据 |
|---|---|---|
| VP-R11-1 | **L2 写提示 + 读流提示必须成对**：单独 store `WBH_FV` 只有 83.07%，单独 load `NOTALLOC_KEEP` 68.71%（≈基线），组合才 90.12%——读提示保证输入流不把 write-back 的 L2 行挤掉。跨算子复用（Hadamard、MLAKVCacheWrite、PagedKVCacheWrite、RoPE）一致。 | `results/{base,store_only,load_only,cand_l2}.json` |
| VP-R11-2 | **`T.copy` 的 `l2_cache_ctrl` 在 GM→UB load 与 UB→GM store 两端都生效**，生成码分别是 `asc_load_l2_cache_mode>(4)` / `asc_store_l2_cache_mode>(8)`；无需改 tiling 结构即可拿到 1.3–1.5× 级加速（b2-2k 114.5→72.8µs；prefill 58→42µs）。 | 生成码 dump：`examples/rope_perf11/perf_opt/profiles/src/{baseline,cand_l2}_llama3-8b-prefill-4k-bfloat16.cce`；`results/cand_l2.json` |
| VP-R11-3 | **小调用 decode 的 block 数不足是 tile 参数可解问题**：`_STEP_PRE_SMALL` 16→8→4 单调改善 decode-b64 5.87→4.55→3.93 µs，过小（2）反而因每块行数少/描述符多回到 5.84µs；甜点由 7 例算术平均实测决定。 | `results/{dec8,dec4,dec3,dec2}.json` |
| VP-R11-4 | **phi（7 µs 小 kernel）本轮有 3.9 点 MBU 的可测收益**：`_BT_SHIFT` 6→3（每次 SimdVF 子块更小）5 rep 7.64→7.30 µs；`_BT_SHIFT=9`、`_NUM_STAGES=2` 均慢。与 round 10 的“噪声内”不同点在于：本轮与 L2 提示叠加后基线变了，且 phi 用 5 rep 中位。 | `results/{phi_ref,phi_bt3,phi_bt9,phi_st2}.json` |
| VP-R11-5 | **算术平均 MBU 口径会把“launch 地板”小 case 的固有低分纳入均值**：本算子 7 例中 2 例 decode 仅 19–22%，要均值 ≥90% 必须让 4 个访存 case 站上 125–151%；团队经验里的“逐 case 看还是均值看”会给出相反结论，报数必须注明口径。 | `results/final_snapshot.json` |
