# SharedExpertMLPFwdOp — Stage 4 Round 7: tiny 区 gate/up 尾波对齐规则

**Task dir** `examples/shared_expert_mlp_perf7` · **baseline (round 6 交付件)** `_baseline_r6.py`
sha256 `44625cdd74d14e09a01892d3ce521828f6e56a7658ba0b8c619de4f58ba8db39` ·
**交付件** `perf_opt/SharedExpertMLPFwdOp.py` sha256 `278fbf486ac31f325e045dbc44dfc1f917713c3c0e0d2494ad8bbc160da54bbc`
（= `cand_k1.py`）。

## R7.1 诊断（kimi-k2-t1 的 tail wave）

- tiny 区（M≤4）gate/up 走非融合 `gemm_nt`（`m=1` 不满足 fused epilogue exact-M 前置），`block_m` 夹到 16；
  `w_gate_up` 的 N = 2S = 36864。默认 `block_n=256` → tiles = `36864/256 = 144 = 5×28 + 4`：
  persistent grid=28 时 4 个 block 多跑第 6 个 tile，其余 24 核空等。
- 实测尾波代价约 **14 µs**（不是 26 µs）：同会话 base `531.655 µs`，改成 `gu_bn=448, gu_ns=2`
  → tiles = `ceil(36864/448) = 83 = 2×28 + 27`（末波 27/28 核）→ `520.229 µs`（−2.15%）。

## R7.2 采纳改动（规则化，非硬编码 shape）

在 `_region_defaults` 的 `tiny` 区新增 `_tiny_gu_bn(2*ffn_size)` 并设 `gu_ns=2`：

```python
def _tiny_gu_bn(n, cores=CUBE_CORES):
    # 16-multiple bn in [256..1008] that fits L1 at block_k=128, ns=2 and
    # maximizes last-wave occupancy tiles / (ceil(tiles/28)*28)
```

- 命中 `kimi-k2-t1`（n=36864）→ `block_n=448`（83 tiles，尾波 27/28）；`ns=2`（L1=(16+448)×128×2×2=237,568 B）。
- 其他区域（decode/prefill）与其它 workload 配置完全不变（`_tiny_gu_bn` 只在 `region=="tiny"` 分支调用）。

## R7.3 实测（同会话交替 A/B，3 轮×2 rep，6 样本中位，`cand_mbu` vs `cand_k1`）

| 项 | base (round6 件) | cand_k1 | Δ |
|---|---:|---:|---:|
| kimi-k2-t1 T_op (µs) | 531.655 | **520.229** | **−2.15%** |
| kimi-k2-t1 MBU | 93.194% | **95.241%** | +2.05 pt |
| 样本 base | 530.04, 530.48, 531.32, 531.99, 532.28, 532.57 | | |
| 样本 cand | 518.77, 519.52, 519.66, 520.80, 520.98, 522.96 | | |

- 护栏（2 rep/单轮）：`ds-v3-t32-bf16` 64.581（round6 64.8–65.0）、`glm45-t32` 36.595（36.37–36.62）、
  `ds-v3-t4096` 1040.796（1041.56）——配置相同/在噪声内。
- 精度：`cand_k1.py --level all` 全过 `[PRECISION_PASS]`（22–26 s）。
- 顺带补测 glm45 `down_bk=384/512`（±`down_ns=2`）：36.65 / 36.95 / 37.03 vs 36.70 基线 → 无收益，否决
  （证据 `results/summaries/g45_*`）。

**round7 快照汇总**（kimi-t1 用交替 A/B 候选中位 520.229；其余 5 例沿用 round6 快照）：
全 6 例算术平均 MFU 36.758% / MBU **67.507%**；MBU 受限 4 例平均 **87.062%**；compute 2 例平均 MFU 93.131%。

## R7.4 复现

```bash
cd examples/shared_expert_mlp_perf7
source perf_opt/env.sh
$PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/_baseline_r6.py --workload kimi-k2-t1 --tag k1_ab_base_r1 --repeats 2
$PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/SharedExpertMLPFwdOp.py --workload kimi-k2-t1 --tag k1_ab_cand_r1 --repeats 2
$PY perf_opt/SharedExpertMLPFwdOp.py --level all
```

## R7.5 限制

- 本地无锁频 `msopprof` 口径；`perf.json`/`MANIFEST.yaml` 冻结未覆盖。
- kimi-t1 剩余 ~16 µs 主要来自 3 个 launch 的 silu_mul 与管线填充；M=1 融合 silu_mul（需特化 epilogue）
  尚未实现（预期再省 ~3–4 µs）。
