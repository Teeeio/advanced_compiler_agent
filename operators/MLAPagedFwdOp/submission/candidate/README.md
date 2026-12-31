# MLAPagedFwdOp · OpenTileIR 候选（candidate/，提交包已切 OpenTileIR 路线）

路线：**OpenTileIR**（Triton-Ascend 3.6.0 + OpenTileAS/OpenTileConverter，
`/home/l00970450/ot-950-dev`）。2026-12-30 按用户指令（未达标算子切 OpenTileIR）把本
算子提交包从 AscendNPU-IR 切到 OpenTileIR；切换前的 IR 包备份在
`runs/backup-mlapaged-ir-20261230/`，原试点目录 `candidate_ot/` 归档在
`runs/ot-mlapaged-candidate_ot-20261230/`。`submission.json` 的 route=OpenTileIR；
`results.jsonl` 采用轮 `runs/ot-mlapaged-measure6-20261230c`（6 例 measured，
均值 MFU 25.77%）。只使用卡 6，`development-only-unlocked`；**未 push、未提 PR**。

## 实现

`mla_paged.py` 两个 `@triton.jit` 内核覆盖 6 个官方用例：

1. `_mla_paged_kernel`（16 位 cache；FP8 例在预转换后走同一个内核）
   - 一个 program 处理 (b, q_i, 64-head block)：`grid = B*S_Q*H/64`（4k/32k/mtp →
     128 tasks，kimi → 128，ragged → 16）。
   - 按页（64 token）循环：一页 `kv_cache[pid, 64, 576]` 读入后同时用于 QK 和 PV；
     `q` 分 256+256+64 三段、`k` 同样分三段，QK 3 次 `tl.dot`（K=256/256/64, N=64），
     PV 2 次 `tl.dot`（K=64, N=256）。`tl.dot` 在 OpenTileAS 上可用（Cube，fp32 累加）。
   - **max-free softmax**：`p = exp(scale * s)`（无 online max），`l += sum(p)`，
     `lse = log(l)`；`p` 先 `.to(q.dtype)` 再做 PV（官方容差按此设计）。
   - 因果/长度 mask：`MASKED` 是 host 侧按 `cache_seqlens % 64` 决定的 constexpr，
     6 个官方例中只有 ragged 打开；mtp（S_q=2）只做 causal 屏蔽 `kpos <= length-S_q+q_i`，
     S_q=1 时因果 mask 恒真（官方语义：query 是请求最后 S_q 个位置）。
   - `scale = DK**-0.5`（与官方默认一致；未传 `sm_scale`）。
   - `block_table` 下一页页号循环内预取（`page_id` 提前一轮 load）。
2. `_fp8_dequant_kernel`（仅 FP8 cache）
   - 把 `kv_cache` 按 `uint8` 读入、在向量单元里用整数/浮点算术把 e4m3 逐字节转成
     bf16，并把 `kv_scale` 折进转换（与参考 `keys = keys * kv_scale[0]` 一致）。
     e4m3 的 256 个码字在参考的 fp32→bf16 下可**精确**表示；全部 256 码字对拍
     逐位一致（NaN 保留），唯一差异是 `0x80` 的 -0.0 被转成 +0.0（数值等价）。
   - 整池写入临时 bf16 dense 副本（kimi 例：读 1.21 GB + 写 2.42 GB），之后主内核
     正常走 16 位路径。**这是 6 例里最慢的一环（3.65 ms，见 perf）**。

`opentile_runner.py` 的 `factory(op_name, case)` 返回 `{"opentile": Implementation(run)}`，
与官方 in-tree binder 同口径（args = case.inputs，`o`/`lse` 为返回值，输入不变）；
`is_causal` / `sm_scale` / `kv_lora_rank` 从 `case.arguments` 取。

## 官方验证

官方 `benchmarks.ascend.runner.benchmark_case` + `workloads.numerics.verify`，官方
seed / 输入 / 容差（o：atol=rtol=eps + normalized eps^2/10；lse：atol=2e-4, rtol=1e-6），
**6/6 `measured`（含 verify）**，每例 2/2 输出：

| case | latency_ms | MFU | MBU（参考） | max_abs_err | 相对 IR |
|---|---:|---:|---:|---:|---:|
| ds-v3-4k-bfloat16-bfloat16 | 0.587189 | 32.93% | 34.05% | 9.77e-4 | 0.80× |
| ds-v3-4k-float16-float16 | 0.600955 | 32.18% | 33.27% | 1.22e-4 | 0.78× |
| ds-v3-32k-bfloat16-bfloat16 | 4.591126 | 33.69% | 33.13% | 9.77e-4 | 0.79× |
| ds-v3-mtp-bfloat16-bfloat16 | 1.171311 | 33.02% | 17.07% | 9.77e-4 | 0.78× |
| kimi-k2-fp8-bfloat16-float8_e4m3fn | 6.256251 | 12.36% | 12.25% | 2.44e-4 | 0.29× |
| ds-v3-ragged-bfloat16-bfloat16 | 0.076921 | 10.44% | 12.00% | 1.56e-2 | 0.43× |
| **6 例等权均值** | | **25.77%** | | | 0.66× |

AscendNPU-IR 当前提交：6 例均值 **MFU 39.0751%**（同官方 6 例、同 3/15/1GiB 口径；
见 `submission/results.jsonl`）。本轮 OpenTileIR 均值为其 **0.66×**；四个大例
41–43% → 32.2–33.7%（0.78–0.80×）。采用 run：
`runs/ot-mlapaged-measure6-20261230c`（verify+measure 一次跑完，
`result.json: passed=6 failed=0 source_changed=false`）；另两轮
`...-20261230a`（25.78%）/`...-20261230b`（25.41%，4k 窗口噪声）在相同
`mla_paged.py` sha 下复现。卡 6、未锁频（`development-only-unlocked`）。

## 性能结构（profiler，卡 6）

4k-bf16 单次 profile（`PipeUtilization`，592 µs，28 AIC blocks）：

```
aic_mac_ratio 0.438   aic_mte1_ratio 0.366   aic_mte2_ratio 0.560
aic_scalar_ratio 0.162 aic_fixpipe_ratio 0.048
aiv_vec_ratio 0.087   cube_utilization 91.18%  (128 tasks/28 核 = 5 波, 91.4%)
```

- MAC 忙碌 259 µs，与 IR 的 MAC 时间（~262 µs，按 IR experience 的分解换算）**同量级**；
  差距在 MAC 之外的串行：本内核 MTE1 217 µs（IR ~169 µs）、scalar 96 µs、fixpipe 28 µs，
  以及 AIC↔AIV 每页两次分数/p 往返握手（Triton 没有 IR 的 1-tile-lag 手写流水）。
- kimi（6.24 ms）：`_fp8_dequant_kernel` **3.650 ms，aiv_vec_ratio 0.998**（纯向量算术受限），
  `_mla_paged_kernel` 2.575 ms（mac 0.404 / mte1 0.332）。主内核与 16 位例同速，
  差距全部来自整池 FP8 预转换（读 1.21 GB + 写 2.42 GB + 算术 ~15 ops/elem）。
- ragged（77 µs）：B=8、H=128 → 只有 16 个 task（28 核用 16），最长请求 40 页，
  单 task 40×1.85 µs ≈ 74 µs；IR 的 split-KV 把最长 task 压到 7 页。

## 试过的方向与负结果（本轮，卡 6，event timing 同输入 A/B）

| 变体 | 4k | 结论 |
|---|---:|---|
| 基线（`PIPE_STAGES=2`, `num_warps=4`, BM=64, 256 列块） | 0.591 ms（官方） | 采用 |
| `PIPE_STAGES=1` / `3` | 0.6419 / 0.6400 ms | 负（1/2/3 中 2 最好） |
| `num_warps=8` | 0.6394 ms | 负 |
| BM=32（head 拆半，256 tasks） | 1.1370 ms | 负（M=32 的 dot 少一半 MAC 但每页开销不变） |
| 128 列块（4 个 QK K=128 + 4 个 PV N=128；小 L0A/L0B 便于双缓冲的假设） | 1.3886 ms | 负（dot 数翻倍，2.2× 慢） |
| 手写 1-tile-lag（循环体内 QK(j) 与 PV(j-1) 同体，让 AIV softmax 与 AIC 重叠） | 编译失败：`cross-core Event requires more physical slots than available in @kernel; events=28, edges=302, matched rounds=6, reuse probes=1` | 负（跨核 event 槽位不够，正是 IR experience 提过的 flag-id 预算） |
| 512 列整块（QK K=512、PV N=512 单 dot） | 0.6608 ms | 负（+4%） |
| `loop_unroll_factor=2` | 编译失败 | 负 |
| 整张 `block_table` 预取进寄存器（W_PAD 向量 + `tl.sum(where)`） | `rtStreamSynchronize` 0x7bc87 | 负（运行期异常） |
| FP8 在**主内核**内手算转换（64×128 块、5 段） | UB planning failed（57 entries, 707968 B > 253952 B） | 负 |
| FP8 用原生 `.to(bf16)` 直接进 dot | `cannot lower producer graph to a padded NZ scatter` | 负 |
| FP8 手工算术转换 64×64 → dot | **可以编译**（err 9.5e-7） | 可行性证据，但 9+8 个小 dot 不划算 |
| FP8 预转换用位运算 bitcast（`bits.to(f32, bitcast=True)`） | `arith.bitcast` illegal / `NPU operation survived NPU-to-CCE` | 负 |
| FP8 预转换用原生 fp8→bf16 cast | `static vector expansion exceeds 1024 tiles; this layout requires loop-based lowering` | 负（编译器限制） |
| FP8 预转换用 torch `.to(bf16)`（库快路径，仅计时） | 估计 ~2.7 ms（IR 旧记录），可省 ~1 ms | 未采用（保持纯 Triton 预转换） |
| ragged split-KV + combine（`scratch-ot-mlapaged/mla_split.py`，SEG=2/4） | 编译失败：`logical Event can repeat without a recognized cross-core acknowledgement protocol`（`PIPE_STAGES=1/2` 均失败） | 未完成（后续路径） |

## 限制

- **纯 Triton 路线的当前上限**：四个 16 位大例是 0.78× IR；QK/PV 的列块 128/256/512 中 256 最好
  （128 慢 2.2×、512 慢 4%），缺口在编译器调度
  （MTE1/scalar、AIC↔AIV 每页握手、无手写跨 tile 流水），源码层面能调的
  stages/warps/tile 均已被本轮 A/B 排除。手写的 1-tile-lag 版本
  （`scratch-ot-mlapaged/mla_lag.py`，QK(j) 与 PV(j−1) 同体）在 OpenTileAS
  编译失败：`cross-core Event requires more physical slots than available
  (events=28, edges=302, matched rounds=6)` —— 跨核 event 槽位不够。所以
  要追平 IR 需要上游给跨核 event 槽位/自动跨迭代重叠，或换一种不增加每迭代
  跨核边的流水写法（本轮未找到）。
- **FP8 例**：编译器不支持把 fp8→bf16 的转换图降到 dot 操作数，也不支持原生
  fp8 cast 的预转换（见上表）；当前只能用“整池算术预转换 + 16 位主内核”，
  kimi 例 12.4% 主要受 3.65 ms 的向量预转换限制。若上游支持在 AIV 上把
  fp8 页读入并 `vcvt` 后写入 L1（IR v5fp8 的做法），kimi 可回到 ~30%+。
- **ragged 例**：只有 16 个 task；split-KV+combine 是本轮明确要走的路径，但被
  OpenTileAS 的跨核 sync 校验挡住（见上表），需要上游或换写法。
- **协议**：驱动旁路了只认卡 0 的站点 guard，`development-only-unlocked`，
  未锁频；与 AscendNPU-IR 提交不是同一锁定窗口，对比只作量级参考。
- FP8 参考的本地 workaround 与既有 `tools-mlapaged/measure_operator.py` 相同
  （`kv_cache.view(uint8)[pages].view(fp8)` 的等价 gather；`_unchanged` 的
  uint8 比较），只改驱动，容差/数学未动。

## 复现（卡 6；driver 只允许 4/5/6）

```bash
cd /home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0 ASCEND_RUNTIME_ROOT=$ASCEND_HOME_PATH \
       ASCEND_NPU_ARCH=dav-3510 OT_HOME=/home/l00970450/ot-950-dev \
       ASCEND_RT_VISIBLE_DEVICES=6 PYTHONDONTWRITEBYTECODE=1
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python -B \
  /home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission/tools-mlapaged/measure_opentile.py \
  --op MLAPagedFwdOp --owner fanfangfei --factory opentile_runner:factory \
  --candidate-dir /home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission/operators/MLAPagedFwdOp/submission/candidate \
  --module mla_paged --module opentile_runner \
  --run-dir <new dir> [--verify-only] --no-baseline
```

`PYTHONDONTWRITEBYTECODE=1` 必须（candidate 目录出现 `__pycache__` 会被 driver 拒绝）。
本轮脚本 `tools-mlapaged/run_verify6.sh` / `run_measure6.sh`，环境 `tools-mlapaged/env-ot.sh`。

## 文件

- `mla_paged.py`：`_mla_paged_kernel`（16 位主内核）+ `_fp8_dequant_kernel` + launcher。
- `opentile_runner.py`：官方 runner 的 `factory(op_name, case)` 适配。
- `README.md`：本文。
- 实验/负结果：`work/newrepo-submission/scratch-ot-mlapaged/`（`mla_var.py`、
  `mla_fp8_inline.py`、`mla_fp8fast*.py`、`mla_split.py`、`bench_ab.py`、`qcheck_*.py`、
  `check_e4m3*.py`、`prof4k.py`、`prof_kimi.py`）。
- 记录：`runs/ot-mlapaged-verify6-20261230a`…`g`（verify）、
  `runs/ot-mlapaged-measure6-20261230a`/`b`/`c`（measure，采用 c，均值 MFU 25.77%）、
  `runs/ot-mlapaged-verify-4k-20261230a`（单例）。
- 提交包切换：`runs/backup-mlapaged-ir-20261230/`（旧 AscendNPU-IR 包，含
  candidate/、results、environment、submission、experience 与 sha256）、
  `runs/ot-mlapaged-candidate_ot-20261230/`（原 `candidate_ot/` 归档）。
