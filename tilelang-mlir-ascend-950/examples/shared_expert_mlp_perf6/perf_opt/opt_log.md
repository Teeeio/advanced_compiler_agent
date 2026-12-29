# SharedExpertMLPFwdOp — Stage 4 Round 6 (MBU 专项): decode 区 down GEMM N-tile 填满单波

**Task dir** `examples/shared_expert_mlp_perf6` · **baseline (round 5 交付件)** `perf_opt/_baseline_r5.py`
sha256 `fd8f4bbdca11624038130aaf5dcb5360b2c4b615c3945bb4b70fa350e2957df5` ·
**交付件** `perf_opt/SharedExpertMLPFwdOp.py` sha256 `44625cdd74d14e09a01892d3ce521828f6e56a7658ba0b8c619de4f58ba8db39`
（= `cand_mbu.py`）。

**本轮目标**：4 个 MBU 受限的小 M case（decode/tiny）按 MBU 口径优化。基线 round5 后：
MBU 受限 4 例 `kimi-k2-t1` 93.31%、`ds-v3-t32-bf16` 85.83%、`ds-v3-t32-fp16` 85.52%、`glm45-t32` 81.65%。

---

## 1. 复用团队经验并实测（MBU 侧）

| 候选 | 来源经验 | 实测结果 | 判定 |
|---|---|---|---|
| `cand_wload_dec.py`：仅 `mt==1`（decode/tiny）给权重 B/W 读加 `NOTALLOC_KEEP`（prefill 不动） | RoPE/Hadamard/FusedMoE 流式读提示 | 交替 A/B（3 轮×2 rep 中位）：t32-bf16 65.50→64.64（−1.32%）但 fp16 64.63→64.77（+0.23%）、glm45 36.73→36.76（+0.09%）、t1 531.94→531.95（0.00%）；**不一致** | 否决 |
| `down_ns=2`（decode down GEMM 流水深度 3→2） | tile/stage 调参 | 交替 A/B：t32-bf16 64.27→65.23（+1.5% 回退）、fp16 65.04→64.94（−0.15%） | 否决 |
| `down_bn=192`（glm45 decode down GEMM：20→27 blocks，填满 28 核单波） | 团队「grid 对齐物理核数 / 一波填满」方法论（王艺华）+ perf4 decode N-tile 规则 | 交替 A/B（3 轮×2 rep）：glm45 36.873→36.2225（**−1.76%**），down kernel 13.30→12.80 µs | **采纳（规则化）** |
| `down_bk=256`、`down_bk=256+down_ns=2`、`down_bn=192+down_bk=256`（glm45） | 同 | 36.87 / 36.85 / 37.55 vs base ~36.7（无收益或变差） | 否决 |
| `block_k=256` / `gu_bk=256+down_bk=256`（kimi-t1） | block_k 加宽 | 531.87 / 534.01 vs base ~531.9（无收益） | 否决 |

## 2. 采纳改动（规则化，非硬编码 shape）

在 `_region_defaults` 的 `decode` 区新增 `_decode_down_bn(hidden_size)` 并设置 `cfg["down_bn"]`：

```python
def _decode_down_bn(n, cores=CUBE_CORES):
    if n <= 0:
        return None
    bn = ((n + cores - 1) // cores + 15) // 16 * 16
    if bn < 16:
        bn = 16
    return min(bn, TUNED_BLOCK_N)
```

- 语义：decode 区 down GEMM（`mt=1`，`w_down` 只读一次）选「保持 `ceil(n/bn) <= 28` 的最小 16 倍数 N tile」，
  把没占满核的 shape 补到单波满载。
- 命中 manifest：`glm45-t32`（hidden=5120）`block_n 256→192`，blocks `20→27`；
  `ds-v3-t32`（hidden=7168）仍为 256（28 blocks，不变）；prefill/tiny 完全不变（tiny 是 tiny 区，prefill 是 prefill 区）。
- diff 相对 round5：新增 `_decode_down_bn` + decode 区内 `cfg["down_bn"] = _decode_down_bn(hidden_size)`。

## 3. 复核（同会话交替 A/B，3 轮×2 rep 中位，`base_r5` vs `cand_mbu`）

| workload | base_r5 中位 (µs) | cand_mbu 中位 (µs) | Δ | base MBU/MFU | cand MBU/MFU |
|---|---:|---:|---:|---:|---:|
| glm45-t32 | 37.106 | 36.374 | **−1.97%** | 80.58% / 10.77% | **82.20%** / 10.98% |

（先前 `down_bn=192` --config 交替 A/B 复核：base 36.873 → 36.2225，−1.76%；down kernel 13.30→12.80 µs。）

其余 case 代码/配置与 round5 等价（`down_bn` 计算值=默认 256 / tiny·prefill 不动），实测：
t32-bf16 64.465→64.999、t32-fp16 64.880→64.928、kimi-t1 532.253→530.598、t4096 1042.414→1041.860
（全部在会话噪声内，生成配置一致）。

**最终 6 例快照（`round6_final` 3 rep；glm45 取交替 A/B 候选中位 36.374）**：
t1 531.323（MBU 93.25%）/ t512 1135.010（MFU 94.62%）/ t32-bf16 65.015（MBU 85.56%）/
t32-fp16 65.250（MBU 85.25%）/ t4096 1041.563（MFU 91.65%）/ glm45 36.374（MBU 82.20%）。
汇总：**MBU 受限 4 例平均 86.564%**；compute 2 例平均 MFU 93.131%；主 case MFU 94.615%；
全 6 例算术平均 MFU 36.757%、MBU 67.175%。

## 4. 精度

`cand_mbu.py --level all` → L0/L1/L2/boundary 全过，`[PRECISION_PASS]`（`max_abs_diff=2.000e+00`，26.4 s）。

## 5. 复现

```bash
cd examples/shared_expert_mlp_perf6
source perf_opt/env.sh
$PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/_baseline_r5.py --workload glm45-t32 --tag mbu2_base_r1 --repeats 2
$PY perf_opt/experiments/harness/capture.py --impl $PWD/perf_opt/SharedExpertMLPFwdOp.py --workload glm45-t32 --tag mbu2_cand_r1 --repeats 2
$PY perf_opt/SharedExpertMLPFwdOp.py --level all
```

## 6. 限制

- 本地无锁频 `msopprof` 口径；`perf.json`/`MANIFEST.yaml` 冻结未覆盖。
- 4 个 MBU 受限 case 中：kimi-t1 93.25% 已是 HBM 屋顶（1.49 TB/s / 1.5）；t32-bf16 85.56% / fp16 85.25%
  距双 launch 地板（~60.3 µs HBM + 启动开销）只剩 1–2 µs，历史已证不可达 90%；
  glm45 本轮 81.65→82.20%，仍受双 launch + 20→27 块未完全填满限制。
- 回滚：`_baseline_r5.py`（`fd8f4bbd…`）恢复 `SharedExpertMLPFwdOp.py`。
