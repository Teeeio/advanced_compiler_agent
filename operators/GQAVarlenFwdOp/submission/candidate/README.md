# GQAVarlenFwdOp · S3 优化收尾候选（13 个文件）

`candidate_sha256 = e1fddbddd64c86c6d21160afec854ded7c5821fec0e2005c2f86e5c8145e5f2e`

- 目标仓库：`Teeeio/advanced_compiler_agent`（`team` 分支，本工作副本 HEAD `5e65835`）。
- 实现来源：开发树 `TileOPs-ascend950`（HEAD `2362d1e9d7f48407867bd2463b0bbfee3ab2c023` + 未提交工作树）。
  **13 个候选文件全部与开发树工作树逐字节一致**（未做候选内改动）；测量期间开发树 `src/` 未改动
  （`source_changed=false`）。
- 新仓规则：**主指标 MBU，目标 80%**（`scripts/stages/catalog.json` 与 `check.py --describe`；不是 MFU）。
  历史 12-17 的 33 例 MFU 14.752% 仅作参考，口径与当前 1.6e12 峰值、官方 3/15/1GiB 计时不可直接比较。

## 1. 文件清单（flat）

| 候选文件 | 开发树来源 | sha256 | 说明 |
|---|---|---|---|
| `varlen.py` | `src/tileops/ops/attention/gqa/varlen.py` | `94c3cebb…` | **HEAD 原样**；GQAVarlenFwdOp 前端（`varlen_call` / `_get_kernel`） |
| `prefill_varlen.py` | `src/tileops/kernels/attention/gqa/prefill_varlen.py` | `836c56d8…` | **HEAD 原样**；`GQAPrefillVarlenFwdKernel`（op `kernel_types["gqa_varlen"]`） |
| `prefill_varlen_ws.py` | `src/tileops/kernels/attention/gqa/prefill_varlen_ws.py` | `478c1bb4…` | **HEAD 原样**；`GQAPrefillVarlenWSFwdKernel` |
| `sliding_window_varlen.py` | `src/tileops/kernels/attention/gqa/sliding_window_varlen.py` | `cc1ef2f8…` | **HEAD 原样**；`GQASlidingWindowVarlenFwdWGMMAPipelinedKernel` |
| `varlen_fp8.py` | `src/tileops/kernels/attention/gqa/varlen_fp8.py` | `a9131e1d…` | **HEAD 原样**；`GQAVarlenFP8FwdKernel` / `GQAVarlenFP8WSFwdKernel` |
| `gqa_varlen.py` | `src/tileops/kernels/ascend/attention/gqa_varlen.py` | `f73b6118…` | 工作树；注册 `ascend`（交付版 v15 基线） |
| `gqa_varlen_v16_overlap.py` | `.../gqa_varlen_v16_overlap.py` | `d40acf37…` | 工作树；注册 `ascend-v16`；默认 `CVGQA_VARLEN_IMPL=v37p` 分支 re-export v37_kt64 并 import v35 |
| `gqa_varlen_v35.py` | `.../gqa_varlen_v35.py` | `8fef9641…` | 工作树；v16 默认分支的 import 依赖（varlen 选中 `ascend-v37kt`，该文件主要服务 GQAPaged prefill） |
| `gqa_varlen_v37_kt64.py` | `.../gqa_varlen_v37_kt64.py` | `3ceed589…` | 工作树；注册 `ascend-v37kt`（KT=64 + ONES=1 + VL0DB=1）；`refusal` 限 `dim in (64,128)`；**online 路径 + group=8 的数值失败见 §6** |
| `gqa_varlen_sidefix.py` | `.../gqa_varlen_sidefix.py` | `da5c086b…` | 工作树；注册 `ascend-v37kt-sidefix`；`TILEOPS_GQAVARLEN_SIDE=1` 时由共享 init import |
| `gqa_varlen_qrope.py` | `.../gqa_varlen_qrope.py` | `5a13421c…` | 工作树；注册 `ascend-v37kt-qrope` |
| `gqa_varlen_qrope_simd.py` | `.../gqa_varlen_qrope_simd.py` | `1cfbf8dd…` | 工作树；注册 `ascend-v37kt-qrope-simd` |
| `gqa_varlen_qrope_qcache.py` | `.../gqa_varlen_qrope_qcache.py` | `50bda204…` | 工作树；注册 `ascend-v37kt-qrope-qcache`（`preferred_over` 覆盖其余 6 个 key） |

**不在 candidate、但默认链会 import 的共享文件**（sha 仅记入 `environment.json.implementation_modules`，
需由公共 PR 单独提交）：

| 共享文件 | sha256 | 作用 |
|---|---|---|
| `src/tileops/kernels/ascend/__init__.py` | `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885` | GQA 默认门（见 §2）与 import 接线 |
| `src/tileops/kernels/ascend/attention/__init__.py` | `f75b1c03b8b9547cd65a0ec7bfe0b49d6698a2261e1443ddc477f9a24f037122` | import `gqa_varlen` 等 Ascend attention kernel |
| `src/tileops/kernels/attention/__init__.py` | `dc5cc80fd1144c77aca4d0ba0a5fe9ea3929824df3c722d64ac73323e454899c` | 导出 4 个 GQA 前端 kernel 给 op |
| `src/tileops/kernels/ascend/attention/nsa_common.py` | `857161683483c3dba8bc18db0d9d1f226064d1432778cc01dae3a6951a869424` | 共享 attention 辅助（工作树 M） |

另：`src/tileops/kernels/attention/varlen.py`、`call_spec.py`、`online_softmax.py`、`varlen_rope.py`
等是多个算子共用的 varlen 基础设施，HEAD 未改，不随包。

## 2. 默认门（全部来自共享 `kernels/ascend/__init__.py`，本轮 shell 未手工 export）

| 环境变量 | 默认 | 作用 |
|---|---:|---|
| `TILEOPS_GQAVARLEN_SIDE` | `1` | import `gqa_varlen_sidefix`（注册 `ascend-v37kt-sidefix`） |
| `TILEOPS_GQAVARLEN_QROPE` | `1` | import `gqa_varlen_qrope` |
| `TILEOPS_GQAVARLEN_QROPE_SIMD` | `1` | import `gqa_varlen_qrope_simd` |
| `TILEOPS_GQAVARLEN_QROPE_QCACHE` | `1` | import `gqa_varlen_qrope_qcache` |
| `TILEOPS_GQAVARLEN_ONLINE_FIX` | `1` | v37 online 路径 sink 修复；**实测与 §6 的 group=8 数值失败无关**（见 §7 反证） |

模块内默认值（未设置时）：`TILEOPS_GQAVARLEN_SIDE_BLOCKS=64`、`TILEOPS_GQAVARLEN_SIDE_NT=8`、
`TILEOPS_GQAVARLEN_QROPE_BLOCKS=64`、`TILEOPS_GQAVARLEN_QROPE_NT=8`、`TILEOPS_GQAVARLEN_QROPE_CACHE=1`、
`CVGQA_VARLEN_IMPL=v37p`、`CVGQA_V32_REF=vec`、`CVGQA_V32_SUM=intl`、`CVGQA_V35_STAGES=8`、
`CVGQA_V35_KL1=5`、`CVGQA_V35_VL1=7`、`CVGQA_V36_KT=64`、`CVGQA_V36_ONES=1`、`CVGQA_V36_VL0DB=1`、
`CVGQA_MAX_SHARE=8`、`CVGQA_L0C=1`、`CVGQA_L0C_FP16=1`、`CVGQA_PAGED_M128=1`、`CVGQA_TILE0_REF=0`、
`CVGQA_TILE0_MARGIN=6`、`CVGQA_TWOPASS=0`、`CVGQA_FP16_STATIC_REF=""`。

**手工激活**（目标树共享 init 的 GQA 门被回退时）：先 export 上表 5 个 `TILEOPS_GQAVARLEN_*`
（建议同时 `export CVGQA_VARLEN_IMPL=v37p`）再 import 这些模块，例如：

```bash
export TILEOPS_GQAVARLEN_SIDE=1 TILEOPS_GQAVARLEN_QROPE=1 \
       TILEOPS_GQAVARLEN_QROPE_SIMD=1 TILEOPS_GQAVARLEN_QROPE_QCACHE=1 \
       TILEOPS_GQAVARLEN_ONLINE_FIX=1 CVGQA_VARLEN_IMPL=v37p
python -c "import tileops.kernels.ascend.attention.gqa_varlen, \
tileops.kernels.ascend.attention.gqa_varlen_v16_overlap, \
tileops.kernels.ascend.attention.gqa_varlen_v37_kt64, \
tileops.kernels.ascend.attention.gqa_varlen_sidefix, \
tileops.kernels.ascend.attention.gqa_varlen_qrope, \
tileops.kernels.ascend.attention.gqa_varlen_qrope_simd, \
tileops.kernels.ascend.attention.gqa_varlen_qrope_qcache"
```

## 3. 路由（7 个注册 key，默认链）

注册 key：`ascend`、`ascend-v16`、`ascend-v37kt`、`ascend-v37kt-sidefix`、`ascend-v37kt-qrope`、
`ascend-v37kt-qrope-simd`、`ascend-v37kt-qrope-qcache`。按 `preferred_over` + 各实现的 `refusal()` 选择：

- **`ascend-v37kt-qrope-qcache`**：RoPE 或 FP8 调用（非 FP8+RoPE、非 FP8+sinks）；RoPE 需
  `dim in {64,128}` 且 `rotary_dim in {32,64,128}`。本轮 8 个 rope 例 + 4 个 FP8 非 sink 例（共 12 例）。
- **`ascend-v37kt-qrope-simd`**：FP8 + sinks（`llama-8b-fp8-sink-float8_e4m3fn-bfloat16`，1 例）。
- **`ascend-v37kt-sidefix`**：非 rope 的 16-bit 例（20 例，含 window/sink 与 long-w1024）。
- **`ascend-v37kt` / `ascend-v16` / `ascend`**：其它实现都拒绝时的回退链；本轮 33 个可测例都命中前 3 个。

## 4. 复现测量

环境（与团队 env312.md 一致，只使用卡 6）：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
export PYTHONPATH="$PWD/src:$PWD"                 # 在 TileOPs-ascend950 根目录
export ASCEND_RT_VISIBLE_DEVICES=6                # 只用卡 6
```

```bash
cd /home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950
python /home/l00970450/work/submit/tools-gqavarlen/measure_operator.py \
  --op GQAVarlenFwdOp --owner fanfangfei \
  --artifact-sha256 e1fddbddd64c86c6d21160afec854ded7c5821fec0e2005c2f86e5c8145e5f2e \
  --case-regex '^(?!gemma)' \
  --candidate-dir /home/l00970450/work/submit/repo/operators/GQAVarlenFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.attention \
  --module tileops.kernels.ascend.attention.nsa_common \
  --module tileops.ops.attention.gqa.varlen \
  --module tileops.kernels.attention.gqa.prefill_varlen \
  --module tileops.kernels.attention.gqa.prefill_varlen_ws \
  --module tileops.kernels.attention.gqa.sliding_window_varlen \
  --module tileops.kernels.attention.gqa.varlen_fp8 \
  --module tileops.kernels.ascend.attention.gqa_varlen \
  --module tileops.kernels.ascend.attention.gqa_varlen_v16_overlap \
  --module tileops.kernels.ascend.attention.gqa_varlen_v35 \
  --module tileops.kernels.ascend.attention.gqa_varlen_v37_kt64 \
  --module tileops.kernels.ascend.attention.gqa_varlen_sidefix \
  --module tileops.kernels.ascend.attention.gqa_varlen_qrope \
  --module tileops.kernels.ascend.attention.gqa_varlen_qrope_simd \
  --module tileops.kernels.ascend.attention.gqa_varlen_qrope_qcache \
  --run-dir /home/l00970450/work/submit/runs/gqa-<tag>-card6-rN
```

- 正确性：官方 `workloads.numerics.verify`（`benchmarks.ascend.runner.benchmark_case`），每例 1 个输出 `o`，
  `checked_outputs == total_outputs == 1`。
- 计时：官方 `benchmarks.ascend.timing.ProfilerTimer`（WARMUP=3、REPEATS=15、1 GiB flush、
  `metric=mean_device_busy_union_ms`）；本机 site guard 只服务设备 0、无 `--clock-config`，故协议标签为
  `development-only-unlocked`，不冒用 `ascend950-profiler-locked-v1`。
- 6 个 gemma4 例用 `--case-regex '^(?!gemma)'` 排除（无实现，见 §6.2）；打包时补 `failed` 行。

### 4.1 驱动里的 FP8 harness 桩（仅 driver，不改 dev 树）

`torch_npu` 的 `aclnnIsClose` 不支持 `DT_FLOAT8_E4M3FN`，官方 `workloads.numerics._unchanged`
（输入保持检查）对 5 个 FP8 例抛 `RuntimeError ... call aclnnIsClose failed, error code is 161002`，
根本还没比数值。参照 Paged / MLAKV 提交的同一处理，`tools-gqavarlen/measure_operator.py` 加了
**driver-only** 的 `_fp8_safe_unchanged`：含 float8 的输入保持检查改用 uint8 位视图 `torch.equal`
（仍是精确比较，rtol=0/atol=0）；输出比较仍是 workload 的 `Exact`（FP8 例 atol/rtol=0.08/0.02 或
0.12/0.04）。dev 树与官方 runner 未改；**正式 runner 在同一 venv 上跑这 5 例会先撞同一 `_unchanged` 错误**，
需要公共 PR 在 `workloads/numerics._unchanged` 补 float8 分支（类似现有 complex-on-NPU 分支）。

## 5. 复现的命令（本轮实际）

- r1：`bash tools-gqavarlen/run_round.sh runs/gqa-20261227-card6-r1`（默认驱动，无 FP8 桩）。
- r2：同一脚本（已含 FP8 桩）→ `runs/gqa-20261227-card6-r2`。
- ONLINE_FIX 反证 probe：`bash tools-gqavarlen/run_probe.sh runs/gqa-probe-onlinefix0-card6`
  （`TILEOPS_GQAVARLEN_ONLINE_FIX=0`，共享缓存）与
  `bash tools-gqavarlen/run_probe_fresh.sh runs/gqa-probe-onlinefix0-fresh-card6`
  （同 env，**干净 `TILELANG_CACHE_DIR=.../tilelang-gqaprobe-fresh`**，确认不是缓存假象）。

## 6. 已知失败（全部如实记录，不补零/不编造）

### 6.1 默认链数值失败：v37_kt64 online 路径 + group=8（9 例，0 计时）

所有 `heads/heads_kv=8` 走 **online 路径**（`lcacc` 仅 bf16 且无 sink）的例在官方 verify 上与参考不一致：

| case_id | dtype/shape | max_abs | mismatch |
|---|---|---:|---:|
| `llama-70b-q-lt-kv-float16` | fp16, 64/8, D=128 | 2.658203125 | 96.1% |
| `llama-70b-short-w256-float16` | fp16, 64/8, w256 | 2.45703125 | 49.5% |
| `llama-70b-long-w1024-float16` | fp16, 64/8, w1024 | 2.6328125 | 49.5% |
| `gpt-oss-uniform-float16` | fp16, 64/8, D=64 | 2.46875 | 69.2% |
| `gpt-oss-q-lt-kv-float16` | fp16, 64/8, D=64 | 3.64453125 | 96.7% |
| `gpt-oss-rope-interleaved-float16` | fp16, 64/8, rope | 2.486328125 | 69.1% |
| `qwen-ragged-rope-float16` | fp16, 16/2, rope | 2.0859375 | 82.3% |
| `gpt-oss-sink-mixed-float16` | fp16, 64/8, sink+w128 | 2.134765625 | 94.1% |
| `gpt-oss-sink-mixed-bfloat16` | bf16, 64/8, sink+w128 | 2.09375 | 74.4% |

对照：同 group=8 的 bf16 无 sink（`gpt-oss-uniform-bfloat16`、`llama-70b-q-lt-kv-bfloat16` 等走 lcacc）
全部通过；group=4 的 llama-8b fp16 全部通过。因此指向 **online 路径的 group=8 行映射/softmax 共享**
（`gqa_varlen_v37_kt64.py` 的 `max_share`/online 分支），不是 shape 或 dtype 预处理问题。

### 6.2 无实现：6 个 gemma4 head_dim=512（failed，0 计时）

所有 7 个注册 key 的 `refusal()` 都要求 `dim in (64,128)`，`base/v16/v37kt` 明确报
`requires head dim 64 or 128, got 512`，sidefix/qrope/qrope-simd/qcache 沿用同一条。6 例
（`gemma4-26b-a4b-ragged-{bfloat16,float16}`、`gemma4-31b-q-lt-kv-{bfloat16,float16}`、
`gemma4-31b-uniform-{bfloat16,float16}`）记 `failed`，需新增 head_dim=512 的 Ascend 实现。

### 6.3 FP8：harness 限制（非 kernel）

见 §4.1；加 driver 桩后 5 例（`llama-8b-fp8-float8_e4m3fn-bfloat16`、`llama-8b-fp8-sink-…`、
`llama-8b-fp8-w256-…`、`llama-70b-fp8-q-lt-kv-…`、`qwen3-fp8-ragged-…`）在 r2 中 verify 通过/计时，
r1 中因未加桩记 failed。

## 7. ONLINE_FIX 反证（避免误修）

`TILEOPS_GQAVARLEN_ONLINE_FIX=0`（共享 init 的 `setdefault` 会被显式 0 覆盖，模块 `_ONLINE_FIX` 实测为
False）对 `llama-70b-q-lt-kv-float16` 与 `gpt-oss-sink-mixed-bfloat16` 在**干净 cache** 下重新编译
（日志 2 次 `begins to compile main`）后，verify 失败值与默认门**逐位相同**
（2.658203125 / 2.09375，mismatch 96.1% / 74.4%）。因此该数值失败与 ONLINE_FIX 无关；
把 ONLINE_FIX 的 `max_share=1` 限定到 `has_sinks` 的候选内修法**不能修好 group=8 online**
（且 sink-mixed bf16/fp16 本身就是 group=8 online，仍会失败），本轮未采用、未写入候选。

## 8. 已知限制

1. 9 例 online-group=8 数值失败未修（需要改 `gqa_varlen_v37_kt64.py` 的 online 路径实现，超出本轮
   S3 收尾、且会改数值路径；建议公共 PR 里用 `max_share`/行分组与 lcacc 路径对齐或调试 group=8 online）。
2. 6 个 gemma4 head_dim=512 例无实现，记 failed。
3. 共享 `kernels/ascend/__init__.py` 的 GQA 门与 `kernels/ascend/attention/__init__.py` 的接线不随候选，
   需要公共 PR；仅还原这 13 个文件到干净 HEAD 树时默认链仍是 `ascend-v37kt`（v37p）。
4. 候选里 5 个 HEAD 原样文件（`varlen.py`、`prefill_varlen.py`、`prefill_varlen_ws.py`、
   `sliding_window_varlen.py`、`varlen_fp8.py`）只是自包含/审计用，行为未改。
5. `gqa_varlen_v35.py` 在候选里是 `gqa_varlen_v16_overlap.py` 默认 `CVGQA_VARLEN_IMPL=v37p` 分支的
   import 依赖（也被 GQAPaged prefill 使用）。
6. 开发环境为共享主机、未锁频、无独占预约；15 样本不删，均值以完整一轮为准。
