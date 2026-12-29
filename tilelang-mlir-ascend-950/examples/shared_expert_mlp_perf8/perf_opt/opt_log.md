# SharedExpertMLPFwdOp — Stage 4 Round 8: decode 区 gate/up 16 倍数 N-tile + 掩码尾块 epilogue

**Task dir** `examples/shared_expert_mlp_perf8` · **baseline (round 7 交付件)** `_baseline_r7.py`
sha256 `278fbf486ac31f325e045dbc44dfc1f917713c3c0e0d2494ad8bbc160da54bbc` ·
**交付件** `perf_opt/SharedExpertMLPFwdOp.py` sha256 `430e39c6720ae645b18aeead5292ace9485cb7e77ff525245a8706fc8e46f092`
（= `cand_k2.py`）。

## R8.1 诊断（ds-v3-t32 gate/up 只用 16/28 核）

- decode 区（4<M≤64）gate/up 融合路径在 `ffn_size=2048`（ds-v3-t32）时：
  `_one_wave_bn` 只能搜 64 的倍数（VL=64），64→32 tiles（2 波，历史实测慢 24%），128→16 tiles。
  因此只开 **16/28 个 Cube 核**，gate/up 声明字节 59.3 MB / 43.8 µs ≈ 1.35 TB/s，单核流式读 ~85 GB/s 被核数限制。
- 非 64 倍数会违反当前 epilogue 的 `block_n % VL == 0` 与“无 tail mask”限制；且 `ffn=2048` 无 64 倍数因子能在
  `ceil(2048/bn) ≤ 28` 内填满（64→32,128→16）。

## R8.2 采纳改动（规则化 + 通用尾块支持）

1. **新增 `_decode_gu_bn(n)`**：decode 区 gate/up 每累加器 N tile 从 16 倍数 `bn∈[64..128]` 取
   最小满足 `ceil(ffn/bn) ≤ 28` 的值。`ffn=2048` → **80**（26 blocks）；`ffn=1536`（glm45）→ 64（24 blocks，原行为）。
   decode 区设置 `gu_bn = 2*bn`、`gu_tail_ok=True`，并沿用 `_decode_bk` 得 `gu_bk=512, gu_ns=2`
   （rows=32+2*80=192, L1=192*512*2*2=393,216 B ≤ 512 KiB；k 步数 56→14）。
2. **新增 `_gemm_nt_gate_up_tail_program`**（仅当 `block_n % VL != 0` 或 `s % block_n != 0` 时构建，原 exact 路径不变）：
   - L1 权重 copy 用 `an = T.min(block_n, s - n0)` 裁剪，`T.copy(..., bg[:an,:])` / `bu[:an,:]`；
   - UB 缓冲按 `n_pad = ceil(block_n/VL)*VL = 128` 分配（`cv_g/cv_u/co` 形状 `(half,n_pad)`），L0C→UB 用静态切片
     `T.dual_copy(cg, cv_g[:, :block_n])`；
   - SimdVF epilogue 按 64-lane chunk 循环，`lanes = min(VL, max(0, an-c*VL))`，
     `mask = T.simd.update_mask(lanes, 32)` 用于 vmul/vexp/vdiv/vsts；
   - 写回用静态分支：`if bx == nt-1: dual_copy(co[:, :tail_n], OUT[..., tail_n])` else `block_n` 宽写出，
     保证每个 `dual_copy` 的 region extent 都是静态值（NV 上 `dual_copy` 不能推符号 extent）。
3. `_decompose` 在 `cfg["gu_tail_ok"]` 且首选候选 `cand0` 合法（16 倍数、`m%bm==0`、`k%bk==0`、`ceil(ffn/cand0)≤28`、
   非 exact N）时走 tail 路径；否则回退原有候选与路径。
4. 只有 `decode` 区设置 `gu_tail_ok=True`（tiny/prefill 不变；glm45 `ffn=1536` 仍走 exact 64）。

## R8.3 实测

### 配置筛查（`ds-v3-t32-bf16`，2 rep，cand_k2）

| 配置 | gate_up kernel | T_op | 说明 |
|---|---:|---:|---|
| 默认（bn=80/26 长尾块，bk=512 ns=2） | **41.66** | **62.78** | 最佳 |
| `gu_bn=192`（**专家建议的均匀 bn=96，22 blocks**） | 42.69 | 64.11 | 更慢（26 核 > 22 核流式） |
| `gu_bk=256` | 42.22 | 63.20 | 变差 |
| `gu_bk=256, gu_ns=3` | 41.86 | 63.17 | 变差 |
| `gu_bk=128, gu_ns=3`（默认旧 K 配置） | 42.91 | 63.80 | 变差 |
| `gu_bn=224`（bn=112, 19 blocks） | 43.61 | 64.78 | 变差 |

### 交替 A/B（3 轮×2 rep，6 样本中位，`cand_k1` vs `cand_k2`）

| workload | base (round7) | cand_k2 | Δ | base MBU/MFU | cand MBU/MFU |
|---|---:|---:|---:|---:|---:|
| ds-v3-t32-bf16 | 64.929 µs | **63.480 µs** | **−2.23%** | 85.668% / 11.486% | **87.624%** / 11.748% |
| ds-v3-t32-fp16 | 64.770 µs | **62.961 µs** | **−2.79%** | 85.879% / 11.514% | **88.346%** / 11.845% |

- 样本 bf16：base `[64.18, 64.43, 64.75, 65.11, 65.67, 66.18]`；cand `[62.76, 62.79, 63.19, 63.77, 63.78, 63.95]`。
- 样本 fp16：base `[64.53, 64.74, 64.75, 64.79, 65.05, 65.21]`；cand `[62.64, 62.66, 62.96, 62.96, 63.06, 63.24]`。
- 护栏：`glm45-t32` 36.554、`kimi-k2-t1` 521.228、`ds-v3-t4096` 1041.000（配置不变/噪声内）。
- 精度：`cand_k2.py --level all` → `[PRECISION_PASS]`（18.7 s；含 B-k-ladder / B-narrow-tiles 等尾块用例）。

**round8 快照汇总**：全 6 例算术平均 MFU 36.874% / MBU **68.368%**；MBU 受限 4 例平均 **88.354%**
（t1 95.241 / t32-bf16 87.624 / t32-fp16 88.346 / glm45 82.204）；compute 2 例平均 MFU 93.131%；主 case 94.615%。

## R8.4 为什么没到专家预测的 91–93%（定量）

- 26 个核的单核流式读数实测 ~54 GB/s：26×54 ≈ 1.41 TB/s，正好等于当前 gate_up 59.3MB/42.0µs=1.41 TB/s；
  要 90% MBU 总需 88.998MB/(0.9×1.6TB/s)=61.8 µs，当前 62.96–63.48 µs，差 **1.2–1.7 µs**。
- `S=2048` 的 16 倍数均匀切分最大只能 26 块（80）；bn=96 只 22 块更少（实测慢 1.3–1.9 µs）；
  bn=64 是 32 块→persistent 两波（历史慢 24%）。要到 28 块需**非均匀宽度**（如 24×80 + 4×32）的混合 epilogue，
  属于下一轮候选，非本轮 uniform 规则可及。
- 专家“Mega-Kernel 单 launch”仍被全局跨核屏障缺失阻断（`T.sync_grid` 无 ascend lowering / 无 ScopedMix 构建），未尝试。

## R8.5 回滚与限制

- 回滚：`278fbf48…`（`_baseline_r7.py` / `kernel/history_version/SharedExpertMLPFwdOp_pre_decode_gu_tail.py`）。
- 限制：本地无锁频口径；冻结 `perf.json`/`MANIFEST.yaml` 未覆盖；非均匀 28 块与 M=1 融合 `silu_mul` 留作后续。
