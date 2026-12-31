# NSAVarlenFwdOp · OpenTileIR 候选（candidate/，提交包已切 OpenTileIR 路线）

路线：**OpenTileIR**（Triton-Ascend 3.6.0 + OpenTileAS/OpenTileConverter，`/home/l00970450/ot-950-dev`）。
2026-12-30 按用户指令（未达标算子切 OpenTileIR）把本算子提交包从 AscendNPU-IR 切到
OpenTileIR；切换前的 IR 包（`candidate/` 10 文件 = 9 个 .py + README，4 例等权均值
MBU 11.2009%、MFU 3.2975%）备份在 `runs/backup-nsa-ir-20261230/`，试点目录 `candidate_ot/`
归档在 `runs/ot-nsa-candidate_ot-20261230/`。`submission.json` 的 route=OpenTileIR；
`results.jsonl` 采用**单一整轮** `runs/ot-nsa-measure4-20261230f`（4 例 measured，
等权均值 MBU **5.3194%** / MFU **1.4713%**；同代码复现轮 d/e 为 5.3062% / 5.3147%；
IR 对比是另一个时间窗的 11.2009%，只能作参照，约 **0.47×**）。只用卡 6、主机 load
average ~100–140、NPU6 温度 ~93°C、`development-only-unlocked`；**未 push、未提 PR**。

## 语义（官方 `workloads/attention/nsa.py::NSAFwdWorkload`，manifest `attention.yaml`）

**本算子不含 top-k 选择**：选择由 workload 预先算好，经
`block_indices[T_q,H_kv,SEL]`（块号相对本序列，升序，`T_q` 为 "none" 哨兵）与
`block_counts[T_q,H_kv]`（有效前缀长度；官方生成器 1..SEL）传入。
输入：`q[T_q,H,D]`、`k/v[T_q,H_kv,D]`（packed；`G=H/H_kv`）、`block_indices`、
`block_counts`、`offsets[N+1]`、`token_indices[T_q,2]=(seq_id, 序列内位置)`；
参数 `is_causal`、`scale`、`block_size`。**唯一输出** `o_slc[T_q,H,D]`（同 dtype）。

```
for s < block_counts: block = block_indices[s]
  pos = block*block_size + j,  row = offsets[seq] + pos
  visible = pos <= qpos (causal) / pos < seq_len (noncausal)
  scores = scale * q[h]·k[row, hkv]   (fp32)
  o[h] = Σ softmax(scores) v[row, hkv]  (h ∈ 本 kv-head 的 G 个 query head)
无可见 key → 输出 0。
```

容差：`Exact()`，dtype 默认 fp16 `rtol=atol=1e-3`、bf16 `1.6e-2`
（`workloads/numerics.py::reference_tolerance`）；另校验输入不被修改。

四例：`prefill-4x2k-float16`、`prefill-2x4k-float16`、`prefill-noncausal-2x4k-float16`、
`prefill-ragged-bfloat16`；`T=8192/8192/8190/1024`，`H=16/16/16/32`，`H_kv=1/1/1/2`，
`D=64/64/64/128`，`SEL=1/4/4/8`，`block_size=32`，`causal=true/true/false/true`，
`dtype=fp16/fp16/fp16/bf16`，`scale=0.1/0.1/0.1/1/sqrt(128)`。

## 实现（`nsa_varlen.py` 单 kernel + wrapper，`opentile_runner.py`）

- 一个 program 负责**同一 KV head 的 `NT` 个连续 packed token**，
  `grid = (T_q // NT) * H_kv`；wrapper 取不超过 8 且整除 `T_q` 的最大 `NT`
  （`D > 64` 或 `SEL >= 8` 时上限 4）⇒ 四例实际 **8 / 8 / 7 / 4**。
- 每 token：加载 `BM=max(16,next_pow2(G))` 行 q 窗口（四例 `G=16` 恰无填充）；
  对 `block_counts` 做**运行时** `tl.range(0, count, num_stages=2)`；每块用标量块号定位
  连续 `[BS,D]` K/V tile；`tl.dot` QK → 行 mask（-1e30）→ fp32 online softmax →
  `p.to(dtype)` → `tl.dot` PV；`l==0` 写 0。
- causal 时用 `bos = t - qpos`（packed 下 `t = bos + qpos`），不读 `offsets`；
  non-causal 才读 `offsets[seq], offsets[seq+1]` 得序列尾。
- `SEL/BS/D/scale/is_causal/NT` 为 constexpr；`offsets`/`block_indices`/`block_counts` 动态。
- 概率在 fp32 softmax 后舍入到输入 dtype 再 P@V（与 IR kernel 同路径）；官方容差为此设置，
  max_abs_err 与 IR 提交逐例相同；未放宽任何容差。
- 不修改输入；只返回 `o`。

### OpenTileAS 3.6.0 codegen 卡点（本轮实测，`scratch-ot-nsa/`）

1. **逐行 gather 进 dot 退化**：把 `SEL*BS` 个槽位摊平、按 `block_indices[s]*BS+j` 逐行
   gather K/V 的版本**正确但极慢**：4x2k **49.4 ms**（约 350× IR），2x4k 133.5 ms，
   ragged 122.2 ms——被降成逐元素标量 GM 访存；按块加载连续 `[BS,D]` tile 后 4x2k 1.1 ms
   （pack 前）。
2. **标量块号 + 连续 `[BS,D]` affine tile 只在运行时 `tl.range(..., num_stages=2)` 循环里
   正确**：循环外直线代码带 clamp 时 `aicore exception`（`rtStreamSynchronize 0x7bc87`），
   不带 clamp 时静默算错（随机 token 错、不可复现）；`tl.static_range` 展开同错；去掉内层
   块循环、用外层 token 流水的 SEL=1 特化（0.207 ms）也算错；外层 `tl.range` + 内层块循环
   正确但 0.329 ms。故 kernel 对 SEL=1 也保留运行时块循环，且 K/V 地址不加 clamp。
3. **profiler（4x2k，pack 前）**：kernel 1452.9 µs；AIC 1268.7 µs 中 **scalar 997.7 µs
   （78.6%）**、MTE2 321.0 µs、MAC 46.6 µs（3.7%）；AIV vec 12.3%。每 token 固定 ~3.4 µs
   （IR ~0.47 µs），每多一个 selected block 只加 ~0.2 µs。⇒ NT pack 是主要收益；NT=16/32
   因展开超预算变慢（2.0/2.1 ms）；`num_warps`=2/8、`pipe_stages`=1/3 均在 ±1% 内。

## 正确性（官方 verify，每例 1/1 输出）

官方 `benchmarks.ascend.runner.benchmark_case` + 官方 reference/容差（`Exact`），
无本地参考桩、未改容差。采用轮 `runs/ot-nsa-measure4-20261230f` 与最终目录复验
`runs/ot-nsa-verify4-20261230g`：**4/4 verified**，`source_changed=false`，
`checked_outputs=total_outputs=1`。逐例 `max_abs_err` 与 IR 提交**完全相同**：

| 官方 case | max_abs_err | IR max_abs_err |
|---|---:|---:|
| `prefill-4x2k-float16` | 0.001953125 | 0.001953125 |
| `prefill-2x4k-float16` | 0.001953125 | 0.001953125 |
| `prefill-noncausal-2x4k-float16` | 0.0009765625 | 0.0009765625 |
| `prefill-ragged-bfloat16` | 0.015625 | 0.015625 |

## 性能与测量口径

- 采用轮 `runs/ot-nsa-measure4-20261230f`（单一整轮；4 例 × 15 样本全保留，
  `records[i].latency_ms == samples_ms[i]`，逐例 max/med ≤1.01，无离群删除）；
  `results.jsonl` 由 `tools-nsavarlen/assemble_openTile.py` 从该轮生成，
  `params/flops/declared_bytes` 取 fork `scripts/stages/cases.json`，MBU/MFU 按
  1.6e12 / 378.4704e12 复算。
- 计时：官方 `ProfilerTimer`（3 warmup / 15 repeats / 1 GiB flush、
  `mean_device_busy_union_ms`），卡 6，`development-only-unlocked`（站点 guard 只认
  device-0，驱动里旁路；无锁频）。**主机 load average ~100–140，NPU6 温度 ~93°C**；
  同代码两轮 d/e 为 5.3062% / 5.3147%，逐例差 <0.1%，仍采用单一整轮 f、未逐例拼接。
  IR 前提交 11.2009% 是另一时间窗的冻结读数，只能作参照（本路线 ~0.47×）。

| 官方 case | latency_ms | MBU | MFU | IR MBU |
|---|---:|---:|---:|---:|
| `prefill-4x2k-float16` | 0.281548 | 7.928% | 1.000% | 16.134% |
| `prefill-2x4k-float16` | 0.485028 | 4.615% | 1.469% | 7.813% |
| `prefill-noncausal-2x4k-float16` | 0.472998 | 4.736% | 1.521% | 7.965% |
| `prefill-ragged-bfloat16` | 0.279680 | 3.999% | 1.896% | 12.892% |
| **4 例等权均值** | | **5.3194%** | **1.4713%** | **11.2009%** |

- 负结果/坑：v1 flat gather 正确但 49.4 ms；NT=2/4/8 在 4x2k 为 1.498*/0.371/**0.281** ms
  （*search 模式噪声大）；NT=16/32 为 1.97/2.09 ms；外层 runtime token 循环 0.329 ms；
  SEL=1 去内层块循环 0.207 ms 但算错；noncausal NT=7 采用、NT=10 为 4.44 ms；
  ragged NT=2/4/8 为 0.282/**0.280**/0.303 ms；fast causal metadata（`bos=t-qpos`）
  4/4 verify、性能噪声内中性。

## 环境、驱动与复现

- 环境：`venv-py3129`（Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 /
  Triton-Ascend 3.6.0 / TileLang 0.1.15）、CANN 9.2.0、DRIVER 26.2.rc1、
  `ASCEND_NPU_ARCH=dav-3510`、`OT_HOME=/home/l00970450/ot-950-dev`、
  `ASCEND_RT_VISIBLE_DEVICES=6`、`PYTHONDONTWRITEBYTECODE=1`。
- harness：`/home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950`
  （`9dfa451`）。
- 驱动：`tools-nsavarlen/measure_opentile.py`（从 `tools-mlakv` 复制，仅
  `MLAKVCacheWriteFwdOp` 才生效的 FP8 参考桩对本算子惰性；未加算子特定桩）。
- 运行（卡 6）：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0 ASCEND_RUNTIME_ROOT=$ASCEND_HOME_PATH
export ASCEND_NPU_ARCH=dav-3510 OT_HOME=/home/l00970450/ot-950-dev
export PATH=$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=6        # 只用卡 6
REPO=/home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950
BASE=/home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission
CAND=$BASE/operators/NSAVarlenFwdOp/submission/candidate
DRV=$BASE/tools-nsavarlen/measure_opentile.py
cd "$REPO"
export PYTHONPATH="$CAND:$REPO/src:$REPO" PYTHONDONTWRITEBYTECODE=1
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python -B "$DRV" \
  --op NSAVarlenFwdOp --owner fanfangfei --factory opentile_runner:factory \
  --candidate-dir "$CAND" --module nsa_varlen --module opentile_runner \
  --run-dir /tmp/ot-nsa-verify --verify-only --no-baseline
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python -B "$DRV" \
  --op NSAVarlenFwdOp --owner fanfangfei --factory opentile_runner:factory \
  --candidate-dir "$CAND" --module nsa_varlen --module opentile_runner \
  --run-dir /tmp/ot-nsa-measure --no-baseline
```

## 局限、回退与下一步

- **局限**：只完整支持 16 位 q/k/v、`D<=128`、`block_size>=16` 且为 2 的幂、`G<=BM`；
  四例之外可运行（NT 自动回退到整除 `T_q`），但未做额外官方验证；无通用 fallback。
- **回退**：`runs/backup-nsa-ir-20261230/` 是切换前 IR 提交包（含 `candidate/` 10 文件与
  4 个材料 + 逐文件 sha），整目录复制回 `operators/NSAVarlenFwdOp/submission/` 即可回退；
  `runs/ot-nsa-candidate_ot-20261230/` 是试点目录。
- **下一步**（先追到 IR 的 0.5× 以上再谈性能）：让上游修“标量块号 + affine tile”的
  codegen（解锁 SEL=1/外层 token 流水；未修正的 SEL=1 特化已是 0.207 ms，约 MBU 10.8%）、
  ragged（H_kv=2、D=128、SEL=8）任务数少（2048 token-kv）考虑 split/合并、AIC↔AIV 跨迭代
  流水、预排连续 tile 的两阶段方案。
- 文件：`candidate/nsa_varlen.py`（sha `114f723415bbe61deacdeb058c278404d07a5aea5640f2e006e3f6c4fa3131fe`）、
  `candidate/opentile_runner.py`（sha `07d021b00ea413b1e0dcf2a0e319d9c65bdd53e98e0c6407d00d9f1f4dc05b2c`）、
  `candidate/README.md`（本文件）。
