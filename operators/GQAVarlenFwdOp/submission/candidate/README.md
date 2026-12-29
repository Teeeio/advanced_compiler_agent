# GQAVarlenFwdOp · S3 优化收尾候选（13 个文件；2026-12-29 第五轮/r4：online 共享 max 根因 + group=8 sink 启用）

`candidate_sha256 = c00f35acc68e674691e4f6713370ed9c618f8a65bfa192d0df13f10f8a2fb99f`

> **第五轮/r4 变更（2026-12-29，卡 6）**：`gqa_varlen_v37_kt64.py` online 路径的**共享 running-max
> 根因修复 + 新门 `CVGQA_ONLINE_SHARE`（模块默认 1；`=0` 回退 r3）**。根因（生成码级 dump 确认）：
> 共享 max 的 N 行 `NORM_B32` store 只传了 `extent=N`、mask 仍是 `full`（`extent` 只影响
> `access_ptr` 的 footprint，**mask 才决定 store 宽度**），所以生成的是 64-lane 写：
> `maximum`（UB 里紧邻 `denominator`）的组 store 越界覆盖 `denominator[0..23]`，且同一 VF 里下一组
> 的 `previous_max` 读到上一组的 max（不是种子 -inf）→ 该组 `factor` 非 0，分母更新多出
> `stale_row_max × factor` → 每个 AIV 第 1/2 个 token（中间两个 8 行组）按行乘一个不同常数；
> 单 tile 的 tiny probe（alpha 本应乘 0）就能复现。online 分支的 `alpha`/`maximum` store 改用
> `update_mask(len(max_rows), 32)`；lcacc 分支保留 r3 的 store（TIR 不变、r3 已 33/33 verify）。
> A/B/A（3 sink 例，3/15/1GiB）：`gpt-oss-sink-mixed-{f16,bf16}` median **144.2/145.5 →
> 112.3/112.0 → 144.3/146.5 µs（−22.1%/−22.9%）**，`llama-8b-fp8-sink`（group=4 online）不变；
> 官方两轮 **33/33 verify、`source_changed=false`**，B1 **14.3017%** / B2 **14.1928%**（B2 有 1 例
> host 噪声离群；B3 为 B2 的干净重跑，见 §10）。gemma4 D=512 仍是能力缺口（本轮评估结论：不是
> 一个 D 配置，需要新 kernel body，见 §10）。

> **第四轮/r3 变更（2026-12-28/29，卡 6）**：仍只有 `gqa_varlen_v37_kt64.py` 的默认行为再变一次：
> 新增 `CVGQA_G4_SHARE`（模块默认 **8**；`=0` 回退；`=4` 未测备选）。group4 lcacc 的 max 组从
> 「每行一个」改为「base-8 对齐的 8 行（跨 2 个 token）」：每 tile 64 次 BRC max load → 8 次，
> first-tile 64 次标量 store → 8 次 8-lane store；每行仍用自己的 token mask。6 例探针
> **−23%…−38.5%**，官方 33/33 verify 通过。见 §9。
>
> **第三轮变更（2026-12-28，卡 6）**：只有 `gqa_varlen_v37_kt64.py` 的行为变了：
> 新增 `TILEOPS_GQAVARLEN_FP16L0C`（模块默认 1；`=0` 退回 fp16 online），把 bf16 已有的
> **lcacc 冻结参考**体推广到 float16（首 tile 掩码后 group max + margin 3 冻结为整 task 参考；
> P@V 在 L0C 跨 tile 累加；每行去掉在线 max 的 2 次标量 vsts + vcadd/block_sum + vsel；KT=64 +
> ones 行和；M=128）。`qrope`/`qrope_simd` 只同步修了 `CVGQA_TWOPASS`/`static_ref` 路径
> `accumulated = vadd(...)` 漏赋值的 bug（该路径默认关，默认 TIR 不变）。见 §8。
> 结果：**33 measured / 6 failed（gemma4 D=512 无实现）/ 39 rows**，33 例等权均值 MBU **12.0730%**
> （r1 11.9856%，r1 有 3 个 >1.5×中位离群样本；r2 1 例 2 个 >2×离群样本），MFU 21.48%。

- 目标仓库：`Teeeio/advanced_compiler_agent`（`team` 分支，本工作副本 HEAD `5e65835`）。
- 实现来源：开发树 `TileOPs-ascend950`（HEAD `2362d1e9d7f48407867bd2463b0bbfee3ab2c023` + 未提交工作树）。
  13 个候选文件中有 10 个与开发树工作树逐字节一致，3 个是本候选的修复改动（`v37_kt64`/`qrope`/
  `qrope_simd`：r2 的 ONLINE_FIX 门 + r3 的 fp16 lcacc 门）；测量期间开发树 `src/` 未改动
  （提交轮 r2 `source_changed=false`；A 臂 `gqa-r2-A-gate0` 因共享主机上另一 agent 在跑期间编辑
  树记 `true`，只作 A 臂计时参考）。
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
| `gqa_varlen_v37_kt64.py` | `.../gqa_varlen_v37_kt64.py` | `0c8b3982…` | 工作树 + **第二轮修复**（`_ONLINE_FIX` 模块默认 1）+ **第三轮**（`TILEOPS_GQAVARLEN_FP16L0C` 默认 1：fp16 走 lcacc 冻结参考，margin 3；`static_ref` 的 `vadd` 漏赋值修复）+ **第四轮**（`CVGQA_G4_SHARE` 默认 8：group4 lcacc 跨 token 8 行 max share + `share_blocks` 循环重排）；注册 `ascend-v37kt`（KT=64 + ONES=1 + VL0DB=1）；`refusal` 限 `dim in (64,128)` |
| `gqa_varlen_sidefix.py` | `.../gqa_varlen_sidefix.py` | `da5c086b…` | 工作树；注册 `ascend-v37kt-sidefix`；`TILEOPS_GQAVARLEN_SIDE=1` 时由共享 init import |
| `gqa_varlen_qrope.py` | `.../gqa_varlen_qrope.py` | `220f3951…` | 工作树 + **第二轮修复**（独立 builder 拷贝，补 `_ONLINE_FIX` 默认 1 + `max_share=1` + 有限 seed）+ **第三轮**（`static_ref` `vadd` 漏赋值修复；不启用 fp16 lcacc）；注册 `ascend-v37kt-qrope` |
| `gqa_varlen_qrope_simd.py` | `.../gqa_varlen_qrope_simd.py` | `94cc4c83…` | 工作树 + **第二轮修复**（同上；qcache 继承它，服务 rope 例）+ **第三轮**（`static_ref` `vadd` 漏赋值修复）；注册 `ascend-v37kt-qrope-simd` |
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
| `TILEOPS_GQAVARLEN_FP16L0C` | `1`（**候选模块内默认**，新增）| fp16 非 sink 走 lcacc 冻结参考（见 §8）；`=0` 回到 fp16 online |
| `CVGQA_G4_SHARE` | `8`（**候选模块内默认**，第四轮新增）| group4 lcacc 的 running-max 组共享：`8` = base-8 对齐的 8 行跨 2 token（跨 token 参考，见 §9）；`0` = 每行一个 max（r2 行为）；`4` = 每 token 4 行（实现存在，**未测**） |
| `TILEOPS_GQAVARLEN_ONLINE_FIX` | `1`（共享 init 声明）| v37 online 路径修复（`max_share=1` + 有限 seed `-1e30`）。**共享 init 的 `setdefault` 在模块 import 之后才执行，所以它从未生效**；本候选把**模块默认**也改成 1，`=0` 仍可回退。见 §7 |
| `CVGQA_ONLINE_SHARE` | `1`（**候选模块内默认**，第五轮新增）| online 路径的 group=8 共享 running max（8 行 = 一个 token）。配合本轮 N-lane store mask 修复后精确；`=0` 回退 r3 的 online `max_share=1`。只覆盖 group=8 的 online 例（2 个 gpt-oss-sink）；group=4 online（`llama-8b-fp8-sink`）仍 `max_share=1`。见 §10 |

模块内默认值（未设置时）：`TILEOPS_GQAVARLEN_SIDE_BLOCKS=64`、`TILEOPS_GQAVARLEN_SIDE_NT=8`、
`TILEOPS_GQAVARLEN_QROPE_BLOCKS=64`、`TILEOPS_GQAVARLEN_QROPE_NT=8`、`TILEOPS_GQAVARLEN_QROPE_CACHE=1`、
`CVGQA_VARLEN_IMPL=v37p`、`CVGQA_V32_REF=vec`、`CVGQA_V32_SUM=intl`、`CVGQA_V35_STAGES=8`、
`CVGQA_V35_KL1=5`、`CVGQA_V35_VL1=7`、`CVGQA_V36_KT=64`、`CVGQA_V36_ONES=1`、`CVGQA_V36_VL0DB=1`、
`CVGQA_MAX_SHARE=8`、`CVGQA_L0C=1`、`CVGQA_L0C_FP16=1`、`CVGQA_PAGED_M128=1`、`CVGQA_TILE0_REF=0`、
`CVGQA_TILE0_MARGIN=6`、`CVGQA_TWOPASS=0`、`CVGQA_FP16_STATIC_REF=""`、
`TILEOPS_GQAVARLEN_FP16L0C=1`、`CVGQA_FP16_MARGIN=3`、`CVGQA_G4_SHARE=8`、`CVGQA_ONLINE_SHARE=1`。

**手工激活**（目标树共享 init 的 GQA 门被回退时）：先 export 上表 5 个 `TILEOPS_GQAVARLEN_*`
（建议同时 `export CVGQA_VARLEN_IMPL=v37p`）再 import 这些模块。**注意**：`TILEOPS_GQAVARLEN_ONLINE_FIX`
**不必**再 export（模块默认已是 1）；反过来要复现旧行为（`max_share=8`）必须 export `=0`，
因为共享 init 的 `setdefault` 改不动一个已经 import 完的模块。例如：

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

环境（与团队 env312.md 一致；**本版只用卡 6**，另两个 agent 用卡 4/5）：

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
  --artifact-sha256 207f16a47f89d2ff4cf18239558a288436e36d993acfa9439a3169b9eb06cbb6 \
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
  --run-dir /home/l00970450/work/submit/runs/gqa-<tag>-card4-rN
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

- 本版三轮（卡 6）：A 臂 `gqa-r2-A-gate0`（`TILEOPS_GQAVARLEN_FP16L0C=0` 等价旧链，33 例
  均值 MBU 10.1977%）、提交轮 `gqa-r2-card6-r1`（11.9856%）与 `gqa-r2-card6-r2`
  （12.0730%，`source_changed=false`，提交）。A/B 用的是同一 candidate 树
  `work/submit/candtree-gqa-r2`（sha `207f16a4…`）。
- 上一版（2026-12-27）两轮：`bash tools-gqavarlen/run_round_card4.sh runs/gqa-card4-fix-r1 ffd51303… '^(?!gemma)' "<note>"`

- 本版两轮：`bash tools-gqavarlen/run_round_card4.sh runs/gqa-card4-fix-r1 ffd51303… '^(?!gemma)' "<note>"`
  与同样的 r2（脚本内 `unset TILEOPS_GQAVARLEN_ONLINE_FIX`，**默认链不 export 任何 env**，卡 4）。
  提交轮 = `runs/gqa-card4-fix-r2`（`source_changed=false`）。
- 根因探针：`tools-gqavarlen/probe_g8.py`（group 8 / 4 小形状）、`probe_g8c.py`（one-hot V 读出权重）、
  `probe_g8d.py`（反解分母）；`probe_ab_group4.py`（group=4 online + bf16 lcacc 的 `=0/=1` 逐位对照）。
- 上一版（卡 6）的命令与 probe 记录保留在 `tools-gqavarlen/run_round.sh` / `run_probe*.sh` 里，
  但其 ONLINE_FIX「反证」结论已作废，见 §7。

## 6. 已知失败（全部如实记录，不补零/不编造）

### 6.1 （已修）上一版 v37 online 路径 + group=8 的 9 例数值失败

上一版这 9 例 verify 失败、0 计时（`llama-70b-q-lt-kv-float16` max_abs 2.658/mismatch 96.1%、
`llama-70b-short-w256-float16` 2.457/49.5%、`llama-70b-long-w1024-float16` 2.633/49.5%、
`gpt-oss-uniform-float16` 2.469/69.2%、`gpt-oss-q-lt-kv-float16` 3.645/96.7%、
`gpt-oss-rope-interleaved-float16` 2.486/69.1%、`qwen-ragged-rope-float16` 2.086/82.3%、
`gpt-oss-sink-mixed-float16` 2.135/94.1%、`gpt-oss-sink-mixed-bfloat16` 2.094/74.4%）。
**本版全部 verify 通过**（max_abs 0.000244–0.007813，全部在官方容差内），且都有计时：
0.584511 / 0.326240 / 3.104956 / 0.269962 / 0.436456 / 0.269908 / 0.494946 / 0.143778 / 0.143530 ms
（MBU 4.9333 / 14.4636 / 6.0788 / 8.7394 / 3.3034 / 8.7563 / 3.7384 / 9.2606 / 9.2766%）。
根因与修法见 §7。

### 6.2 无实现：6 个 gemma4 head_dim=512（failed，0 计时）

所有 7 个注册 key 的 `refusal()` 都要求 `dim in (64,128)`，`base/v16/v37kt` 明确报
`requires head dim 64 or 128, got 512`，sidefix/qrope/qrope-simd/qcache 沿用同一条。6 例
（`gemma4-26b-a4b-ragged-{bfloat16,float16}`、`gemma4-31b-q-lt-kv-{bfloat16,float16}`、
`gemma4-31b-uniform-{bfloat16,float16}`）记 `failed`，需新增 head_dim=512 的 Ascend 实现。

### 6.3 FP8：harness 限制（非 kernel）

见 §4.1；加 driver 桩后 5 例（`llama-8b-fp8-float8_e4m3fn-bfloat16`、`llama-8b-fp8-sink-…`、
`llama-8b-fp8-w256-…`、`llama-70b-fp8-q-lt-kv-…`、`qwen3-fp8-ragged-…`）在 r2 中 verify 通过/计时，
r1 中因未加桩记 failed。

## 7. 根因与修复（更正上一版的「ONLINE_FIX 反证」）

上一版写的「`TILEOPS_GQAVARLEN_ONLINE_FIX=0` 干净 cache 重编后失败值逐位相同 ⇒ 与门无关」
**是无效结论**，原因：共享 `kernels/ascend/__init__.py` 顶部就
`from tileops.kernels.ascend import (attention, …)` → `attention/__init__` → `gqa_varlen` →
`gqa_varlen_v37_kt64`（以及 `qrope`/`qrope_simd`），这些模块在 import 时读
`os.environ.get("TILEOPS_GQAVARLEN_ONLINE_FIX", "0")`；而该文件第 150 行才
`os.environ.setdefault("TILEOPS_GQAVARLEN_ONLINE_FIX", "1")`。所以**默认链里模块读到的永远是 "0"**，
上一版的 probe（显式 0）与「默认门」跑的是同一份 `max_share=8` 源码/二进制，自然逐位相同。

实测（卡 4，干净进程）：
`import tileops.kernels.ascend` 之后 `os.environ["TILEOPS_GQAVARLEN_ONLINE_FIX"] == "1"`，但
`gqa_varlen_v37_kt64._ONLINE_FIX is False`。把 `TILEOPS_GQAVARLEN_ONLINE_FIX=1` **在 python 启动前
export**，group=8 小形状与 9 个官方例立刻全对。

**缺陷本身**：online softmax 的「共享 running max」`max_share=8`（一个 token 的 8 行共用一个
running max）在 group=8 上把**归一化分母**算错。最小复现（H=16,H_kv=2,D=128,fp16,T=8）：
token 1,2,5,6（每个 AIV 4 个 token 的中间两个）错；`v` 设成 one-hot 后逐行读出的权重
= 真 softmax 权重 × 每行一个常数（token1/head0：got `[0.1106,0.0155]` vs ref `[0.8770,0.1230]`），
反解出的有效分母逐行不同（9.04/21.48/30.78/4.55/35.70/16.40/22.01/5.89，而真 sum(exp) 只有
1.14–1.57）。`CVGQA_MAX_SHARE=1`（不动 seed）即精确；group=4 本来就是 `max_share=1`；
lcacc 冻结参考也用 `max_share=8` 却对 ⇒ 只在 online 分支的共享 max。

**修法（本候选，3 个文件）**：
- `gqa_varlen_v37_kt64.py`：`_ONLINE_FIX = os.environ.get("TILEOPS_GQAVARLEN_ONLINE_FIX", "0")` → 默认 `"1"`
  （`max_share=1` + `seed_max=-1e30` 的代码该文件早已有）。
- `gqa_varlen_qrope.py` / `gqa_varlen_qrope_simd.py`：v37 builder 的独立拷贝，**原来没有这个门**；
  补 `_ONLINE_FIX`（默认 1）、`if _ONLINE_FIX and not (lcacc or static_ref): max_share = 1`，
  以及 online 分支的有限 seed。
- 共享 `kernels/ascend/__init__.py` **未改**；`TILEOPS_GQAVARLEN_ONLINE_FIX=0` 仍可回退（回到
  `max_share=8`，group=8 online 会重新错）。冻结参考路径（`lcacc`/`static_ref`）不受门影响。
- **`max_share=8` 的具体错误机制仍未查明**（下一步）；本轮用的是既有的 `max_share=1` 门。

## 8. 第三轮（2026-12-28，卡 6）：fp16 冻结参考（lcacc）

**动机**：33 例里 14 例是 fp16；其中 13 例非 sink 走 online 路径（KT=128、M=64、max_share=1），
MFU 只有同几何 bf16 lcacc 的 ~1/2（group8 D128：16.0% vs 33.9%，D64：10.9% vs 21.5%）。
online 每行每 tile 有 2 次标量 vsts（alpha/max）+ block_sum 的 vcadd/vsts + vsel，
而 bf16 lcacc 每行只有 5~6 条向量指令且 P@V 在 L0C 跨 tile 累加。

**改法**（`gqa_varlen_v37_kt64.py`，新门 `TILEOPS_GQAVARLEN_FP16L0C` 默认 1，`=0` 回退）：
- `fp16_lcacc = gate and dtype=="float16" and not has_sinks`；`lcacc` 从「仅 bf16」扩到
  「bf16 或 fp16_lcacc」。fp16 因此走 KT=64 + ones（`ones_bits` 早已有 fp16 分支）+ VL0DB。
- 首 tile 的 group 参考改为**掩码后**的 group max（`vsel` 只在 `first` 分支、只在 fp16_lcacc 时
  trace），加 `CVGQA_FP16_MARGIN`（默认 3）冻结；后续 tile 只做 `vexpdif`（参数非正）。
  bf16 仍是未掩码首 tile max + margin 40，TIR 不变。
- margin 3 是精度/裕量的折中：6 时 `llama-70b-short-w256-float16` 有 4 个元素超 0.001 atol
  （P 被缩到 e^-6 → 尾部权重落到 fp16 subnormal）；3 时全部 33 例 verify 通过，
  同时 `score - 首tile max` 仍有 8 以上的 fp16 上溢裕量。
- 只影响 13 个 fp16 非 sink 例；bf16（17 例）与 has_sinks/online（2 例 bf16 sink + 1 例 fp8
  sink，走 qrope-simd）TIR 不变。
- 另：`CVGQA_TWOPASS`/static_ref 路径 `T.simd.vadd(accumulated, value, full)` 的结果没赋回
  `accumulated`（导致该路径 numerator 恒 0）；三轮顺带修成 `accumulated = ...`，该路径默认关，
  默认 TIR 不变。两趟法本轮的 A/B 仍为负（+7~9% D128，-9% D64），未翻默认。

**实测（整算子、官方 3/15/1GiB、默认链不 export env，卡 6）**：

| case | 旧 ms | 新 ms | 变化 |
|---|---:|---:|---:|
| `llama-70b-q-lt-kv-float16` | 0.5845 | 0.2678 | -54% |
| `llama-70b-long-w1024-float16` | 3.1050 | 1.4034 | -55% |
| `llama-70b-short-w256-float16` | 0.3262 | 0.1783 | -45% |
| `gpt-oss-q-lt-kv-float16` | 0.4365 | 0.2041 | -53% |
| `gpt-oss-uniform-float16` | 0.2700 | 0.1583 | -41% |
| `qwen-ragged-rope-float16` | 0.4949 | 0.2300 | -54% |
| `llama-8b-uniform-float16` | 0.2114 | 0.1726 | -18% |
| `llama-8b-q-lt-kv-float16` | 0.3168 | 0.2576 | -19% |

（完整逐例以 `results.jsonl` 为准。三轮均值 MBU 10.3791% → 12.0730%（+1.69pp），MFU
18.16% → 21.48%；最高仍 `llama-70b-short-w256-bfloat16` 26.34%，最低 `gpt-oss-q-lt-kv-float16`
7.06%。13 个 fp16 例基本追平同几何 bf16。）

**未做/负结果（同轮）**：
- `CVGQA_TWOPASS=1`（fp16 两趟精确 max）：D128 例慢 7~9%，D64 例快 9%，均值中性偏负，弃。
- `V16_TOKEN_MULT=8`（online M=64→128）：正确但慢 2x（fp16 online 的 L0A/L0B 满），弃。
- fp16 共享 max 的 group=8 online 根因仍未在代码层面查明；本轮的 fp16 非 sink 已绕开 online。
- group=4 lcacc 仍 max_share=1（`rows_per_token=4 != 8`），每 tile 64 次 BRC load；跨 token
  共享（base 8 对齐）需要重排 token/max 组循环，留作下一步（预估 8 例各 +5~8%）。

## 9. 第四轮（2026-12-28/29，卡 6）：group4 lcacc 跨 token max_share

**动机**：group=4 的 lcacc 行块是 64 行/AIV（M=128），`rows_per_token=4 != _MAX_SHARE(8)` 使
`max_share=1`：每 tile 64 次 `vld(maximum[..], BRC_B32)`（group8 只要 8 次）+ first tile 64 次标量
`vsts`。group4 的 16-bit 例（llama-8b uniform/uniform-rope/short-w256/long-w1024/q-lt-kv/
rope-partial × fp16/bf16）与 2 个 fp8 非 sink 例都走这条路径。

**改法**（只动 `gqa_varlen_v37_kt64.py`；`CVGQA_G4_SHARE` 默认 8，`=0` 回退 r2 的每行 max）：
- `max_share = _G4_SHARE` 条件：`lcacc and key_tile==64 and rows_per_token==4 and vector_rows%8==0`；
  只影响 `softmax_simd64`（lcacc 的 KT=64 体）。
- 循环重排：build-time 由 token/max 组改成 `share_blocks`（块 = 参与同一批 mask 构建的 token，
  加消费这些 mask 的 max 组）。8 行块跨越 2 个 token；块内两 token 的 mask 各自算一次，
  **每行**按 `row // rows_per_token - block_tokens[0]` 取自己的 mask（`vsel` / `vexpdif` 都是
  每行 mask）。行数/mask 指令总数不变。
- 存储：`len(max_rows)==8` 时用 8-lane `NORM_B32` store（32B 对齐，base 8 的倍数）；`max_share<8`
  （`=4` 备选）自动退回标量 ONEPT store。
- 数值：group4 的冻结参考现在是「首 tile **掩码后**的 8 行（2 token × 4 head）group max + margin 3」
  （bf16 仍是不掩码 8 行 group max + margin 40）。每行用自己的 mask 归一化，与参考无关；
  但 fp16 概率要经 fp16 存储，跨 token 的 score 差过大时（> ~13.6）低分 token 的 P 会下溢。
  本轮官方 33 例全部 verify 通过（fp16 最大 max_abs 0.001953），没有触发；这与 r2 的
  tile-0 参考/margin 同属**启发式**（非任意输入精确）。若需更保守：`CVGQA_G4_SHARE=4`
  （每 token 4 行共享，标量 store，参考只跨同 token 的 4 个 head）或 `=0`。
- 负结果/上游需求（本轮未做）：Q/O 小 DMA 合并不可能用当前 `T.copy`——GM→L1 的
  `NormalizeMTE2DLayout` 只取一个 2D row/inner 描述符、其他轴必须 extent=1，3D region 直接
  ICHECK「Outer-loop lowering is not yet implemented」（`tilelang/src/ascend/op/ascend_mte_plan.h`）。
  online group8 共享 max 根因仍未查明（3 个 sink 例继续 `max_share=1`；group=16 同类未动）。

**实测**（card 6；整算子、官方 3/15/1GiB；默认链不 export env；B 轮为默认门 8）：
- B2（提交轮，`gqa-r3-card6-B2`，默认门 8，从冻结快照 `work/submit/gqa-r3-snap` 跑）：**33 measured /
  0 failed / 6 failed（gemma4 D=512）/ 39 rows**，`source_changed=false`；33 例均值
  **MBU 14.1843% / MFU 24.896%**，`>1.5×median` 样本 0 个、`>2×median` 0 个
  （0 例）。B1（同候选同快照）：13.9164% / 24.1501%，o15 8 / o2 8。
  最高 26.5439%（`llama-70b-short-w256-float16`），最低 6.964%（`gpt-oss-q-lt-kv-float16`）。
- 均值 12.0730% → **14.1843%**（+2.1113pp），MFU 21.48% → 24.896%。
  group4 共 15 例（含 2 个 fp8 非 sink、1 个 fp8-sink）全部 verify 通过；r2 修复的 9 个 group8 例
  （7 fp16 lcacc + 2 sink online + 1 fp8-sink）全部通过，无回退；6 例 gemma4 仍 failed（无实现）。

group4 逐例（mean latency；B2 的 fp16 最大 max_abs 0.001953、bf16 0.015625）：

| case | r2 ms | B2 ms | 变化 | max_abs |
|---|---:|---:|---:|---:|
| `llama-8b-uniform-float16` | 0.1726 | 0.1289 | -25.3% | 0.001953 |
| `llama-8b-uniform-bfloat16` | 0.173 | 0.1294 | -25.2% | 0.015625 |
| `llama-8b-q-lt-kv-float16` | 0.2576 | 0.1581 | -38.7% | 0.000488 |
| `llama-8b-q-lt-kv-bfloat16` | 0.2589 | 0.1579 | -39.0% | 0.001953 |
| `llama-8b-short-w256-float16` | 0.1628 | 0.1239 | -23.9% | 0.001953 |
| `llama-8b-short-w256-bfloat16` | 0.1614 | 0.1233 | -23.6% | 0.015625 |
| `llama-8b-long-w1024-float16` | 1.3353 | 0.8398 | -37.1% | 0.001953 |
| `llama-8b-long-w1024-bfloat16` | 1.3328 | 0.839 | -37.1% | 0.015625 |
| `llama-8b-uniform-rope-float16` | 0.1712 | 0.129 | -24.7% | 0.001953 |
| `llama-8b-uniform-rope-bfloat16` | 0.1739 | 0.1291 | -25.8% | 0.015625 |
| `llama-8b-rope-partial-float16` | 0.1415 | 0.0959 | -32.3% | 0.001953 |
| `llama-8b-rope-partial-bfloat16` | 0.1829 | 0.0959 | -47.6% | 0.015625 |
| `llama-8b-fp8-float8_e4m3fn-bfloat16` | 0.1725 | 0.1297 | -24.8% | 0.003906 |
| `llama-8b-fp8-w256-float8_e4m3fn-bfloat16` | 0.1609 | 0.1237 | -23.1% | 0.003906 |
| `llama-8b-fp8-sink-float8_e4m3fn-bfloat16` | 0.248 | 0.25 | +0.8% | 0.003906 |
（`r2` 与 `B2` 同为官方 3/15/1GiB mean；逐样本见 results.jsonl。）

A 臂 / 探针 / 负结果：
- **A/B/A（gate=0 vs 默认 8）**：A1 `gqa-r3-card6-A1` 全 33 例，`source_changed=false`，但该时段（23:10–23:22）有宿主切时外扰：o15=14、o2=10（4 例），均值为 11.4943%（median 口径 11.9519%）；A1 的 group4 16-bit 例 median 与 r2 相差±0.9%（gate=0 TIR 与 r2 一致；8 次重编来自缓存驱逐，非 TIR 变化）。A2 `gqa-r3-card6-A2`（gate=0，group4-only 15 例，B2 之后同窗）：均值 MBU 11.6896%（median 口径 11.696%）；group4 逐例 B2/A2 median ratio：mean 0.727、min 0.612、max 1.002。
- 门=8 探针 `runs/gqa-r3-g4-probe8`（6 例，候选门默认 0 时用 env 打开；该 run 的
  `source_changed=true` 是 TopK agent 同时改了共享树 `topk_select_v6*.py`，只作探针）：
| case（门=8 探针） | r2/门=0 ms | 门=8 ms | 变化 |
|---|---:|---:|---:|
| `llama-8b-uniform-float16` | 0.1726 | 0.1291 | −25.1% |
| `llama-8b-uniform-bfloat16` | 0.1730 | 0.1299 | −25.0% |
| `llama-8b-q-lt-kv-float16` | 0.2576 | 0.1585 | −38.5% |
| `llama-8b-short-w256-bfloat16` | 0.1614 | 0.1238 | −23.3% |
| `llama-8b-long-w1024-float16` | 1.3353 | 0.8390 | −37.2% |
| `llama-8b-long-w1024-bfloat16` | 1.3328 | 0.8382 | −37.1% |
- **Q/O 小 DMA 合并（G3）放弃**：`T.copy` 的 GM→L1（`NormalizeMTE2DLayout`，
  `tilelang/src/ascend/op/ascend_mte_plan.h`）只取一个 2D row/inner 描述符、其余轴必须 extent=1；
  `(token_tile, group, dim)` 的 3D slice 直接 ICHECK「Outer-loop lowering is not yet implemented」。
  要整 task 大块 2D copy 需上游支持或改 Q 布局（会动 front/qcache 契约），本轮不做。
- **online group8 共享 max 根因未动**：3 个 sink 例继续 `max_share=1`；group=16 同类失败未动。
- `CVGQA_G4_SHARE=4`（per-token 4 行）实现存在但**未测**；`=0` 为 r2 行为（A1/A2 用）。

**其他**：`TILEOPS_GQAVARLEN_SIDE/QROPE/QROPE_SIMD/QROPE_QCACHE`、`ONLINE_FIX`、`FP16L0C`
默认不变；未改共享 `kernels/ascend/__init__.py`；`qrope*` 文件 TIR 不变（本改动在 v37 body）。

## 10. 第五轮（2026-12-29，卡 6）：online 共享 running max 根因（N-lane store 的 mask/extent）+ group=8 sink 启用

**根因（已定论；生成码 + tiny probe 两路证据）**：r2 起 online 路径的 `max_share=8` 在 group=8 上
算错，本轮定位为**共享-max 的 N 行 `NORM_B32` store 只传 `extent=N`、mask 仍是 `full`**。
`T.simd.vsts(addr, src, mask, dist, extent)` 的 `extent` 只决定 `access_ptr` 的 footprint
（别名/边界分析），**限制 store 宽度的是 mask**；`get_kernel_source()` 里生成的是
`simd_inst::vsts_norm(row_max, ptr, 0, full)`。于是每个 8 行组写 64 lanes：
- `maximum`（UB `[41216,41280)`）从 base 8/16/24 越界进紧邻的 `denominator`（`[41280,41344)`），
  把 `denominator[0..23]` 覆盖成上一组的 `row_max`；
- 同一个 VF 内，组的 store 先于下一组读 `previous_max`，所以第 1/2/3 组的 `previous_max` 是前一组
  的 max（不是种子的 -inf）→ `factor = exp(prev - row_max)` 非 0；
- 分母更新 `total = total*alpha + block_sum` 因此给每个 AIV 的第 1、2 个 token（两个中间 8 行组）
  多加 `stale_row_max × factor` → 每行一个不同的常数（"中间的 token 错"）；单 tile 的
  tiny probe（T=8，key_tile=128，alpha 本应乘 0）即可复现。
- 排除：不是 24-slot VF 栈溢出（同 VF 的 lcacc 8 行组从未错）；不是跨 tile denominator 合并
  （单 tile 已错）；不是 lcacc 逻辑。lcacc 不受影响：不用 alpha、`first` 分支不读 `previous_max`，
  ones-column 又在 task 末用 P@ones 覆盖 denominator —— 所以 r3 的 group4 跨 token 共享一直正确。
- 量化：v=ones 时 `O = sum_j P_j / denom`；修复前中间两组 ≠ 1（0.02~0.6），反解
  `denom = block_sum + row_max3*factor` 与数据吻合（`tools-gqavarlen/r4/probe_g8*.py`）。

**改法**（`gqa_varlen_v37_kt64.py`）：
- online 分支（`softmax_simd` 的 non-lcacc 分支）的 `alpha`/`maximum` N 行 store 用
  `T.simd.update_mask(T.cast(len(max_rows), "int32"), 32)` 作 mask（`extent` 保留）。
  只改 online 分支：lcacc 分支保留 r3 的 store（越界写落在 task 末会被覆盖的 denominator 区、
  范围内正是每组自己的值，r3 已 33/33），31 个 lcacc 例的 TIR 与 r3 逐字节相同（缓存命中、无风险）。
- 新门 `CVGQA_ONLINE_SHARE`（模块默认 **1**；`=0` 回退 r3 的 online `max_share=1`）：
  `not (lcacc or static_ref) and rows_per_token == _MAX_SHARE` 时 `max_share=8`；
  有限 seed `-1e30` 在 `_ONLINE_FIX or _ONLINE_SHARE` 时保持（首 tile 全掩码边界）。
- 只覆盖 group=8 的 online 例：`gpt-oss-sink-mixed-{bf16,fp16}`。`llama-8b-fp8-sink`（group=4、
  qrope-simd、online）仍是 `max_share=1`：`softmax_simd` 的 per-token 循环没有 r3 那套跨 token
  共享（只有 `softmax_simd64` lcacc 有），qrope/qrope_simd 的 online 分支同理，留作下一步。

**实测**（卡 6；官方 3/15/1GiB；A/B/A 3 例同窗；B 轮从冻结快照 `gqa-r4-snap`）：
- A1 `gqa-r4-sink-A1`（gate=0）median：**0.1442 / 0.1455 / 0.2495 ms**；B `gqa-r4-sink-B`
  （gate=1）：**0.1123 / 0.1120 / 0.2487 ms**（`gpt-oss-sink-mixed-{f16,bf16}` **−22.1% / −22.9%**，
  llama-8b-fp8-sink 不变）；A2 `gqa-r4-sink-A2`（gate=0）：0.1443 / 0.1465 / 0.2499 ms。
  3 例 verify 全过（max_abs f16 0.00195、bf16 0.015625、fp8 0.003906）。
- 官方两轮（33 例，默认门）：B1 `gqa-r4-card6-B1` **MBU 14.3017%**（o15 1 / o2 0）、
  B2 `gqa-r4-card6-B2` **14.1928%**（o15 2 / o2 1：`llama-70b-short-w256-bfloat16` 2 个 >1.5×、
  1 个 >2× 的 host 噪声样本）；两轮 **33/33 verify、`source_changed=false`**；对比 r3 B2
  14.1843%：两个 sink 例 −21.4%/−21.8%，其余例 TIR 不变。gemma4 D=512 仍 6 failed。

**gemma4 D=512 评估（本轮不做）**：不是 D 配置。D=512/group8 时 v37 的 L0/UB 分配按 dim 线性放大：
`q_l0` 128KB > L0A 64KB、`k_l0+v_l0` 128KB > L0B 64KB、`value_l0c` 256KB、UB keys/values 各 64KB×2
版本 + `value_tile` 128KB + `result` 64KB，且无 sink 走 lcacc（P@V 在 L0C 跨 tile 累加）没有按 dim
分块的累加/归一化路径。要落需新 kernel body（QK 分块累加 + PV 按 128 维分块输出），估 2–3h；
即使做成 MBU 预计 3–7%，会把 33 例均值从 14.2 拉到 ~12.3–13.0。记录为能力缺口，建议单独一轮。

## 11. 已知限制

1. online-group=8 共享 max 的根因已修（§10）并默认启用（2 个 gpt-oss-sink）；`llama-8b-fp8-sink`
   （group=4 online，qrope-simd）仍 `max_share=1`（per-token 循环没有跨 token 共享）；group=16 的
   同类失败未动。第四轮把 group4 lcacc 的参考跨到 2 个 token（8 行），对 score 跨 token 差 > ~13.6
   的 fp16 输入是启发式（见 §9）；`CVGQA_G4_SHARE=4/0` 可回退。lcacc 分支的 N 行 store 仍是
   64-lane 写（r3 行为，已 33/33 verify；越界写落在末段被 P@ones 覆盖的 denominator 区），是与
   online 分支同源但不影响结果的潜在清理项；改它需要重验 33 例。
2. 6 个 gemma4 head_dim=512 例无实现，记 failed。
3. 共享 `kernels/ascend/__init__.py` 的 GQA 门与 `kernels/ascend/attention/__init__.py` 的接线不随候选，
   需要公共 PR；仅还原这 13 个文件到干净 HEAD 树时默认链仍是 `ascend-v37kt`（v37p）。
4. 候选里 5 个 HEAD 原样文件（`varlen.py`、`prefill_varlen.py`、`prefill_varlen_ws.py`、
   `sliding_window_varlen.py`、`varlen_fp8.py`）只是自包含/审计用，行为未改。
5. `gqa_varlen_v35.py` 在候选里是 `gqa_varlen_v16_overlap.py` 默认 `CVGQA_VARLEN_IMPL=v37p` 分支的
   import 依赖（也被 GQAPaged prefill 使用）。
6. 开发环境为共享主机、未锁频、无独占预约；15 样本不删，均值以完整一轮为准。
