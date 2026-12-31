# GQAVarlenFwdOp · OpenTileIR/Triton 提交候选（candidate/；2026-12-30，卡 4）

**状态：官方 verify 39/39 通过，官方 ProfilerTimer（3/15/1GiB）39/39 measured；
39 例等权均值 MBU 9.386%（IR 前提交 12.7744%），13/39 例延迟低于 IR；`source_changed=false`。**

> **路线切换（2026-12-30，卡 4）**：按用户指令「所有未达标算子都切 OpenTileIR」，本提交包从
> AscendNPU-IR r6（39/39，均值 MBU 12.7744%，candidate_sha256 `c887f1d4…`）切到 OpenTileIR。
> 旧包备份 `runs/backup-gqavarlen-ir-20261230/`（r6 的 15 文件 candidate + results /
> environment / submission / experience + 逐文件 sha + README）；试点目录 `candidate_ot/` 归档
> `runs/ot-gqavarlen-candidate_ot-20261230/`；`submission/candidate/` 即本 3 文件。采用单一整轮
> `runs/gqa-varlen-ot-v13-full39`（39/39 measured，未逐例拼接、15 样本全保留）；`route=OpenTileIR`、
> `stage=optimization`、`status=active`。**未 push、未改共享 tree**（`workloads/`、`benchmarks/`、
> OpenTileAS 均未动）。

| 文件 | sha256 |
|---|---|
| `candidate/gqa_varlen.py` | `eb51876dcdb26de7904e5caa3aa32bffb5ec64b4170b54e92b1bd23a5574429f` |
| `candidate/opentile_runner.py` | `205d148dfa15ed3428dc9bccd739ff54917f916a146cfdb27889f0d7725bfbca` |
| `candidate/README.md` | 不计入 candidate_sha256（check.py 只哈希非 .md） |
| 驱动 `tools-gqavarlen/measure_opentile.py` | `ad2a2d335584959afcdd2c2e7ff88c0473dade8c93d615a1c37f58a3f30e3890` |
| **candidate_sha256（check.py 口径）** | **`555420cdf4fb0325db8ede3c31e2f26af6146ae38493973664a0867fa5601e63`** |

- 运行：`runs/gqa-varlen-ot-v13-full39/`（`result.json`：passed 39/0/`source_changed=false`；
  `environment.json`：reservation owner `fanfangfei`、card `4`、protocol
  `development-only-unlocked`、warmup 3 / repeats 15 / flush 1 GiB、repo `9dfa451`、
  device `Ascend950PR_9579`）。
- 环境：`source tools-gqavarlen/env-ot.sh`（venv-py3129、CANN 9.2.0、`ASCEND_NPU_ARCH=dav-3510`、
  `OT_HOME=ot-950-dev`、`ASCEND_RT_VISIBLE_DEVICES=4`、`PYTHONDONTWRITEBYTECODE=1`），
  经 `bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python -B <driver> ...`
  启动（OpenTile backend `opentile_ascend`）。**只用卡 4**。
- 未 push、未提 PR；是否合入/发布由 lead 统一处理。

## 1. 语义要点（workloads/attention/gqa/varlen.py）

- packed THD：`q[T_q,H,D]`、`k/v[T_kv,H_kv,D]`、`cu_seqlens_q/kv`；请求 b 的 q 行
  `[cu_q[b], cu_q[b+1])`，kv 同理；`G = H // H_kv`。
- **bottom-right 对齐**：请求内 q token i 的位置 `offset + i`（`offset = kv_len - q_len`），
  k token j 的位置 `j`；causal 为 `kv_pos <= q_pos`。无可见 key 的 q 行输出 0。
- `score = q@k^T * sm_scale`（默认 `D**-0.5`），可选 `softcap*tanh(s/softcap)`，fp32 softmax，
  `P@V`，输出 cast 到 q dtype（或 out_dtype）。
- `sinks`：每 query head 一个未缩放 fp32 logit，只进分母；`-inf` 禁用、`+inf` ⇒ 该 head 输出 0。
- RoPE：neox（i ↔ i+R/2）/ interleaved（相邻通道），通道 > R 直通；q 用
  `pos = offset + i`、k 用 `pos = j`；先按 fp32 旋转再 cast 回输入 dtype。
- fp8：q/k/v e4m3fn + 每 (b,hkv) 的 q/k/v_scale，fp32 反量化后 cast 到 `out_dtype`(bfloat16) 再算；
  reference 先乘 scale 再 `.to(out_dtype)`。
- 容差：fp16 1e-3 / bf16 1e-2（atol=rtol）；fp8 (0.08, 0.02)（含 RoPE 时 (0.12,0.04)）；官方 verify
  另有 query-zeroed control；输出只有 `o`，输入槽 11 个（调用方按需只传 5/10/11 个）。

## 2. 实现（3 个 Triton kernel）

1. `_gqa_varlen_kernel`（attention）：grid `(B*H, ceil(max q_len/BM))`，每 program 一个
   (request, query head, query block)，`hkv = h//G`。Q 以常量行 stride `H*D` 的仿射 2-D tile
   载入，K/V 以 `H_kv*D`；kv block 范围按 causal/window 裁剪；fp32 online softmax（running max +
   rescale）；`sinks` 以 `m=sink, l=1` 初始化并在 `+inf` 行把输出置 0。neox RoPE 在核内融合：
   两个半宽 `tl.dot`（partial R 再加一个直通 dot），不需要通道拼接。`BM=BN=128`（D≤128）；
   D=512 时 `BM=32, BN=64`（UB 放不下 128×512 的 acc）。
2. `_rope_interleaved_kernel`：interleaved RoPE 的**独立预旋转**（见 §3 坑 2）。每 program 一个
   token × 全部 heads，grid = T；用 3 个连续读（`x[j]`, `x[j+1]`(偶数位用), `x[j-1]`(奇数位用)）
   + 奇偶掩码在 fp32 旋转，写回同 interleaved 通道序；输出按 no-RoPE 路径送入 attention。
   （neox 仍走核内融合，实测比预旋转快。）
3. `_dequant_fp8_kernel` + `_e4m3_to_f32`：uint8 位视图 → 软件 e4m3→f32 → 乘 per-(b,hkv) scale →
   cast 到 out_dtype，`BM=32, D` 的 tile（每 program 一个 (request, head)）；q 的 scale 用
   `h//G`，k/v 用 hkv。之后走 16-bit 路径（复用 MLAPaged 候选的 `_e4m3_to_f32` 写法）。
   驱动 side 增加 driver-only 的 `_unchanged` float8 uint8 位视图分支（官方 verify 的
   input-preservation 检查在 `aclnnIsClose` 上不支持 float8）；参考计算未改、容差未放宽。

## 3. OpenTileIR 3.6.0 踩坑（都有实测/最小复现）

1. **`tl.reshape` + `tl.split` 不能用于 load 后的 tile**：opentileas 报
   `CCE lowering requires a static contiguous memref base`（reshape 被折进 load 成 strided
   memref，后续 cvt 无法降）。曾想用它在寄存器里解 interleave，编译失败。
2. **stride-2 全局 load 喂 `tl.dot` 会被 miscompile**：kernel 内做 interleaved RoPE 时
   （`q[2i]`/`q[2i+1]` 两路 stride-2 喂 QK dot，grid>1、循环、softmax、V 都在），Q tile 的行
   `>= BM/2` 读成 0；同样形状/掩码/循环的孤立 probe（`V=identity` 可反读出 P）是对的，故是
   codegen 交互而非寻址。证据：`runs/gqa-varlen-ot-v1-verify-all16`（24/28 通过、4 个
   interleaved 数值错）、`v3…/v6…`（换成预旋转后通过）。`tl.dot` 本身在 neox 分半/partial、
   D=64/128/512、q-lt-kv、window、sinks 下都正常。
3. **UB 上限**：`_dequant_fp8_kernel` 的 `BM=128,D=128` 展开 9 个 fp32/int32 临时量 =
   528 KiB > 253952 B，opentileas 报 `[PlanMemory] UB planning failed`（ptx 侧
   `rtStreamSynchronize 0x7bc9b`）；tile 改 `BM=32` 后 135 KiB，通过。gemma D=512 的 attention
   同样放不下 128×512 fp32 acc，`BM=32, BN=64` 才通过。
4. **masked / 非仿射 load 会被 scalarize（很慢）**：interleaved 预旋转最初用
   `mask=t_ok` 的 3-D tile + `tl.minimum/maximum` 移位读 → 40–50 ms；改成 grid=T 无 mask +
   clamp + 3 个连续读后 6.7 ms；stride-2 读也是同样量级的慢。对照：同一 elementwise kernel
   不带移位读时 34 µs（2048×64×64）。这是当前 interleaved 两例 6.7 ms 的主因。
5. **`--verify-only` 之外**：`source_fingerprint` 在共享树上可能被别的 agent 改动；本轮
   `source_changed=false`。
6. 运行期 AICORE abort 会打印 `rtStreamSynchronize failed 0x7bc9b`（UB 溢出/错误代码路径），
   一次坏 launch 会污染后续用例（后续全 failed）；以 `results.jsonl` 逐例 traceback 定位。

## 4. 实测（3/15/1GiB，卡 4，`development-only-unlocked`）

- **39/39 verified**；`max_abs_err` 与 IR 同值或更优（fp16 0.000244–0.001953、bf16
  0.001953–0.015625、fp8 0.00390625）。无删样本；检测到 1 个 >2× 中位样本：
  `llama-8b-short-w256-float16`（max/median 2.09、stdev/median 28.1%），保留并披露。
- 注：driver 默认的 catalog 路径 `repo.parent/scripts/stages/cases.json` 在本 checkout 不存在，
  故 `results.jsonl` 里 driver 写的 `mbu_pct` 为空/0；下表 MBU 用同一 catalog
  （`checktmp-selscan-ot/scripts/stages/cases.json`）的 `declared_bytes` 按官方公式
  `declared_bytes/(latency*1e-3)/1.6e12*100` 离线算出，已用 IR `results.jsonl` 的 `mbu_pct`
  逐例核对同口径。
- **均值 MBU 9.386**（IR 12.7744）；最快 23.41%（`llama-8b-short-w256-bfloat16`），最低
  0.33%（`qwen-ragged-rope-*`）。去掉 4 个 interleaved-rope 例后均值 10.42%。
- 分桶（OT 均值 MBU / IR 均值 MBU / OT÷IR 延迟中位）：
  uniform 4 例 17.40 / 17.52 / 1.05；window 8 例 15.49 / 17.90 / 1.26；
  q-lt-kv 6 例 6.28 / 10.32 / 1.73；sink+window 2 例 13.85 / 11.84 / 0.86；
  gemma D=512 6 例 5.75 / 4.00 / **0.71**；rope neox 4 例 8.26 / 18.71 / 2.36；
  fp8 5 例 7.65 / 10.64 / 1.40；rope interleaved 4 例 0.34 / 11.81 / **34.1**。
- **13/39 例 OT 快于 IR**：所有 uniform/window 小例（0.85–0.94）、6 个 gemma（0.66–0.72）、
  fp8-sink（0.72）等；最慢的是 interleaved-rope（42×/26×）、qwen-ragged-rope（26×）。
- gemma D=512 是 OT 明显占优的一类（IR 的 v38 D512 kernel 4.0% 均值，OT 5.75%）。

## 5. 复现

```bash
cd /home/l00970450/advanced-compiler/team/guoyihua/opentile-workflow/TileOPs-ascend950
source /home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission/tools-gqavarlen/env-ot.sh
SUB=/home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission
bash /home/l00970450/ot-setup-public/scripts/setup/opentile/ot.sh run python -B \
  "$SUB/tools-gqavarlen/measure_opentile.py" --op GQAVarlenFwdOp --owner fanfangfei \
  --factory opentile_runner:factory \
  --candidate-dir "$SUB/operators/GQAVarlenFwdOp/submission/candidate" \
  --module gqa_varlen --module opentile_runner \
  --run-dir "$SUB/runs/<new-run>" --case-regex '.' --no-baseline
# 单例 verify：... --case-regex '^llama-8b-uniform-bfloat16$' --verify-only
```
单例序列：`v1`（首次 verify）→ `v2`（interleaved 失败）→ `v4`（28 例 16-bit 非 fp8）→
`v9`（interleaved/qwen/partial）→ `v11`（fp8 5 例）→ `v12`（gemma 6 例）→ `v13`（全 39 例）。
提交用整轮 = `v13`，由 `tools-gqavarlen/assemble_openTile.py` 转成 `results.jsonl`（39 行，
`params/flops/declared_bytes` 取 fork `scripts/stages/cases.json`，`mbu_pct/mfu_pct` 按 check.py
口径重算；`samples_ms` 15 个全保留，`records[i].latency_ms == samples_ms[i]`）。
自检：`bash scripts/check-gqavarlen-ot.sh`（用 fork `scripts/stages` 最新版在临时树里
`--seal` → `check` → `--preview` → `--pr-body`；`--base upstream/team` 在独立 worktree 中跑）。

## 6. 局限与下一步（按收益排序）

1. **interleaved RoPE 预旋转太慢（6.7 ms，42×）**：根因是移位读被 scalarize；已试过
   masked 3-D tile（更慢）、clamp（当前）、int16/fp16 bitcast（opentileas 编译失败）。
   下一步：affine 指针偏移（需要 edge padding/guard）、或让编译器支持 stride-2 load 进 dot
   （则可在核内融合，P 读 cos/sin 的 gather 也一并消除）。4 例，均值 MBU 0.34→若到 neox 水平
   (~8) 可把全量均值从 9.39 拉到 ~10.2。
2. **neox rope 1.96–2.79×**：partial 例 3 个 dot（2×半宽 + 直通）比 IR 单核慢；可试
   `BM/BN` 调参、预旋转路径（当前 254 µs 已比预旋转版 638 µs 快）或 partial 直通合并。
3. **fp8 1.36–2.51×**：独立 dequant 预 pass（4 个 kernel/调用）；融合进 attention 需要
   原生 fp8 载入（当前 lowering 不支持 cast 进 dot），或把 dequant 输出换布局/流水。
4. q-lt-kv 1.5–1.7×、长时间窗口 1.4–1.7×：grid/BM/BN 与 L2 复用未调；可作为下一步
   tile 搜索（q_lens/kv_lens 倾斜时按 offset 调 BM/BN）。
5. 覆盖：39/39 已通过 verify 与 timed；本试点不追求追上 IR（均值 0.73×，13 例更快），
   结论是 **OpenTileIR 路线对 GQAVarlenFwdOp 可行**（varlen 语义、sinks/window/softcap/
   rope/fp8/gemma 全部可表达），但 interleaved-rope 与 fp8/rope 的预 pass 需要编译器或
   kernel 结构上一轮优化才能进入正式替换。
