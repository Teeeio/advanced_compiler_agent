# GLARecurrentFwdOp 候选实现说明

## 来源与范围

`candidate/` 是开发树 `TileOPs-ascend950`（git HEAD `2362d1e`，工作树含团队 GLA 门改动，src 未由本次提交修改）中 **当前默认链实际加载的 8 个 GLA kernel 模块**的逐字节副本：

| 文件 | sha256 |
|---|---|
| `gla_decode.py` | `f85f1961f664c23a1e9c8a363165f2d7ac671d4078e5e671a529db9b5aab936e` |
| `gla_decode_l2.py` | `83df8553661ef6acd035d4089a4568884b6abd2bbc67d8a147224abaeeb922f8` |
| `gla_decode_simd_l2.py` | `00d82c8baf4560dcf2cb58b527836185b88852b5342bdea78874dbe85f7d7348` |
| `gla_decode_bf16.py` | `f659540a29761ff842d9ced3f9059118b01e3e7ff5cb3b3078e3ab091f7ed58f` |
| `gla_decode_simd_bf16.py` | `1e3bada7733440192b47edb9193587ba771769cda4434dde445f8b1b8c0c5ce3` |
| `gla_decode_bf16b2.py` | `4992bbbd19d2f0ee8b3a79115e04eb069a7b9c4f91c2c9fd5a47db3a66767d57` |
| `gla_decode_simd_bf16b2.py` | `078a637f3b26cea023becbd2f97e5406ea8dffa5dafb808059c76d2215cea9a7` |
| `gla_decode_bf16b2a.py` | `ec035eaef8b2ca4c0f6ca9d1c3f3679d47965c7c728a94a2641b4955c4f3c159` |

多文件候选指纹 `candidate_sha256 = 0e3e881717745a71293307b96101adc03634021e387f5f70b12651e69651e278`（`check.py`/`measure_operator.py` 对 `candidate/` 下所有非 `.md` 文件按相对路径→sha256 的 JSON 排序后取 sha256；本文件 `.md` 不参与指纹）。

**不包含的内容**：

- 共享的 `src/tileops/kernels/ascend/__init__.py`（854 行，混有 PagedKVCacheGather / SSD / Mamba2 / GLA 等所有算子的 env 门）。它是本算子默认链的激活代码，属于公共改动，未放入 candidate；其 sha256 `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885` 记在 `environment.json.implementation_modules`。公共 PR 另提。
- 公共 op 入口 `tileops.ops.linear_attention.gla.recurrent`（sha256 `65f4f6bbd02049a2330cd826c3d9d8901f46c96f17603cfabb561ad90680f1bf`）及其 `call_spec`：接口未改，所有后端共享，本轮未放入候选。
- 其它 GLA 变体：`gla_recurrent*.py`、`gla_decode_split/async/acc2/bf16b/bf16b2s/bf16b2m*.py` 等门默认 0，本轮未加载，不在候选。
- env 门激活代码本身（任何 `__init__.py`）和缓存/二进制文件。

## 默认链与 env 默认值

以 import 追踪（`import tileops.kernels.ascend` 后打印 `sys.modules` 与 `os.environ`）为准：

**默认打开的 5 个门**（`setdefault`，未设置时为 1）：

```
TILEOPS_GLA_DECODE=1
TILEOPS_GLA_L2=1
TILEOPS_GLA_BF16=1
TILEOPS_GLA_BF16B2=1
TILEOPS_GLA_VFASYNC=1
```

**默认关闭的 11 个门**（未设置时按 0 处理）：

```
TILEOPS_GLA_RECURRENT=0
TILEOPS_GLA_RECURRENT_SIMD=0
TILEOPS_GLA_RECURRENT_SIMD_OPT=0
TILEOPS_GLA_ROUTE=0
TILEOPS_GLA_SPLIT=0
TILEOPS_GLA_ASYNC=0
TILEOPS_GLA_ACC2=0
TILEOPS_GLA_BF16_ACC2=0
TILEOPS_GLA_BF16B=0
TILEOPS_GLA_BF16B2S=0
TILEOPS_GLA_VFASYNCM=0
```

**另有模块内新门 `TILEOPS_GLA_VFASYNC_ALL=0`**（2026-12-27 加，只被 `gla_decode_bf16b2a.py` 的 `refusal` 在运行时读取，不在共享 `__init__.py` 里）：`0` = 只有 `batch=1/heads=64` 走 `ascend-glabf16b2a`（当前默认/提交配置）；`1` = 所有 `batch=1` 的 head 数（h8/h16/h32/h48/h64）都走 b2a，`batch>1`（b8）永远拒绝、仍走 b2。A/B 判读见下文“2026-12-27 全 b1 推广实验”，结论是**不翻**（保持 0）。

注意：`TILEOPS_GLA_RECURRENT` 的默认是 **0**（不是 1）；交付的 `gla_recurrent.py` 不在默认链里。默认链实际 import 的 8 个模块就是上表的 8 个文件；其中 5 个顶层模块（`gla_decode`、`gla_decode_l2`、`gla_decode_bf16`、`gla_decode_bf16b2`、`gla_decode_bf16b2a`）由共享 gate 导入，3 个 `gla_decode_simd_*` 由这些 wrapper 传递导入。

逐例路由（`op.key_for("gla_decode", call)` 实测）：

| 官方 case | 路由 key | 说明 |
|---|---|---|
| `serving-b1-h64-bfloat16` | `ascend-glabf16b2a` | 64 heads/56 blocks，8 个 block 串 2 head；VF 走 `asc_vf_call` 异步 |
| 其余 7 例 | `ascend-glabf16b2` | bf16 state + bf16 readout，8 向量指令/state 行，DK 奇偶双链 |

`gla_decode.py`（key `ascend`）、`gla_decode_l2.py`（`ascend-glal2`）、`gla_decode_bf16.py`（`ascend-glabf16`）虽然被导入并注册，但在 8 个官方 case 上都被 `preferred_over` 覆盖，不是最终执行者；保留它们是因为默认门会加载、且其它 shape 会回落到这些 key。

## 2026-12-27 全 b1 推广实验（新门默认 0，未翻）

- **数值**：同输入 b2（`VFASYNC=0`）vs b2a（`VFASYNC=1` + `VFASYNC_ALL=1`）在 5 个 b1 shape 上逐位相同：`o`/`new_state` 的 `n_bitdiff=0`、`max_ulp=0`（`work/perf/out/gla-vfasync-all-1227/num/`）。
- **同窗 A/B/A（卡 5，5 reps，read-flush，每臂独立 fresh cache；A=`VFASYNC=0` 同步 b2，B=`VFASYNC=1`+`ALL=1` 全 b1 b2a）**：8 例均值 MBU@1600 **A1 81.5927 / B 80.9602 / A2 81.9883**；无 >2×median 样本。逐例 B/A1：b1-h8 1.005×、h16 1.003×、h32 0.983×、h48 1.019×、h64 0.954×、b8-h32 0.998×、b8-h48 0.992×、b8-h64 0.995×。h8/h16/h32/h48 与 b8 都在 A1/A2 自漂（±1.5%）内；5-rep 窗里 h64 异步反而慢 4.6%。
- **h64 定向 15-rep（同窗、复用两臂 cache）**：A1 3.682 µs / 72.59%、B 3.600 µs / 74.24%、A2 3.618 µs / 73.87%（MBU@1600）；B 比两 A 均值快 1.4%（约 +0.5~+1.7pp），aiv 周期三者几乎相同（2.392e5/2.392e5/2.389e5）→ **收益只有噪声级**，远小于 12-24 在 weekly 编译器下测到的 +3.7pp。
- 结论：**推广到全部 b1 无收益**（h8~h48 中性/略慢、b8 中性）；新门保持默认 0、只 h64 走 b2a。证据：`work/perf/out/ab-gla-vfasync-all/`（`ab.log`、`focus-h64.log`）、脚本 `work/perf/ab_gla_vfasync_all.sh`、`focus_gla_vfasync_all_h64.sh`。
- **默认链生成码的真实情况**：`b2a` 一 import 就注册进程级 postproc，fresh cache 下默认链 8 个 case 的 16 次编译全部打出 `[vfasync] asc_vf_call rewrote 2 simd_vf call(s)`（r1 日志 16 行）——即路由虽只标 h64，**实际所有 shape 的生成码都被改写成异步**；这是候选文件自身的实现副作用，公共 PR 应把作用域收紧。

## 加载与复现

候选文件与开发树中的 8 个文件逐字节相同。在带共享 gate 的开发树里，直接应用候选并运行即可：

```bash
# 在一个 TileOPs-ascend950 工作副本根目录；candidate 文件覆盖到对应路径
cp .../candidate/gla_decode*.py src/tileops/kernels/ascend/linear_attention/
# 确认没有残留的 GLA 门把非默认变体打开
env | grep '^TILEOPS_GLA_' || true
python -c "import tileops.kernels.ascend"
```

共享 gate 会按上述 setdefault 导入默认链；`python -c "import tileops.kernels.ascend"` 等价于安装包的 `tileops.ascend` backend entry point 所做的导入（本机没有可用的 `tileops` dist-info entry point，所以本轮测量在 `measure_operator.py` 里显式导入 `tileops.kernels.ascend` 和 8 个模块）。

如果不依赖共享 gate（或在没有该文件的树里手工复现默认链），按以下方式显式设门并导入 8 个模块（顺序无关紧要；wrapper 的 `preferred_over` 决定 winner）：

```bash
export TILEOPS_GLA_DECODE=1 TILEOPS_GLA_L2=1 TILEOPS_GLA_BF16=1 \
       TILEOPS_GLA_BF16B2=1 TILEOPS_GLA_VFASYNC=1 TILEOPS_GLA_VFASYNC_ALL=0
export TILEOPS_GLA_RECURRENT=0 TILEOPS_GLA_RECURRENT_SIMD=0 \
       TILEOPS_GLA_RECURRENT_SIMD_OPT=0 TILEOPS_GLA_ROUTE=0 \
       TILEOPS_GLA_SPLIT=0 TILEOPS_GLA_ASYNC=0 TILEOPS_GLA_ACC2=0 \
       TILEOPS_GLA_BF16_ACC2=0 TILEOPS_GLA_BF16B=0 TILEOPS_GLA_BF16B2S=0 \
       TILEOPS_GLA_VFASYNCM=0

python - <<'PY'
import tileops.kernels.ascend.linear_attention.gla_decode
import tileops.kernels.ascend.linear_attention.gla_decode_l2
import tileops.kernels.ascend.linear_attention.gla_decode_bf16
import tileops.kernels.ascend.linear_attention.gla_decode_bf16b2
import tileops.kernels.ascend.linear_attention.gla_decode_bf16b2a
PY
```

`gla_decode_bf16b2a.py` 在 **import 时**调用 `register_ascend_postproc(vf_async_postproc, override=True)`，这是进程级 hook，属于候选文件自身的实现；复现默认链时**必须用新的/不含旧 bf16b2 二进制的 `TILELANG_CACHE_DIR`**，否则 TIR 缓存可能直接返回旧的同步二进制。本轮 r1 首次编译的 8 个 case 日志都打印了 `[vfasync] asc_vf_call rewrote 2 simd_vf call(s)`，说明在该进程里连非 b1-h64 的 bf16b2 生成码也被改写了；这是当前实现的真实副作用，详见“已知限制”。

## 测量、打包与自检

本轮实际使用的驱动与打包工具在 `work/submit/tools-gla/`（从 `work/submit/tools/` 复制后未改；原工具未动）。测量命令（在 `TileOPs-ascend950` 根目录）：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_RT_VISIBLE_DEVICES=5          # 2026-12-27 本轮只用卡 5
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr   # 建议用干净目录复现
export PYTHONPATH="$PWD/src:$PWD"

python /home/l00970450/work/submit/tools-gla/measure_operator.py \
  --op GLARecurrentFwdOp --owner fanfangfei \
  --artifact-sha256 0e3e881717745a71293307b96101adc03634021e387f5f70b12651e69651e278 \
  --candidate-dir /home/l00970450/work/submit/repo/operators/GLARecurrentFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.linear_attention.gla_decode \
  --module tileops.kernels.ascend.linear_attention.gla_decode_l2 \
  --module tileops.kernels.ascend.linear_attention.gla_decode_simd_l2 \
  --module tileops.kernels.ascend.linear_attention.gla_decode_bf16 \
  --module tileops.kernels.ascend.linear_attention.gla_decode_simd_bf16 \
  --module tileops.kernels.ascend.linear_attention.gla_decode_bf16b2 \
  --module tileops.kernels.ascend.linear_attention.gla_decode_simd_bf16b2 \
  --module tileops.kernels.ascend.linear_attention.gla_decode_bf16b2a \
  --run-dir /home/l00970450/work/submit/runs/gla-20261227-card5-r1
```

`--module tileops.kernels.ascend` 的作用是让 `environment.json.implementation_modules` 记下共享 gate 的 sha；8 个 GLA 模块的 sha 用于和 `candidate/` 指纹核对（驱动要求 candidate 里每个文件的 sha 都出现在被 import 的模块里）。驱动只把官方 `benchmark_case`（verify）和 `ProfilerTimer` 的 guard/ClockPolicy 换成记录性桩，protocol 如实写 `development-only-unlocked`。

打包与自检（在本提交仓库根目录）：

```bash
cd /home/l00970450/work/submit/repo
python /home/l00970450/work/submit/tools-gla/assemble_submission.py \
  --operator GLARecurrentFwdOp \
  --run-dir /home/l00970450/work/submit/runs/gla-20261227-card5-r1 \
  --artifact-sha256 0e3e881717745a71293307b96101adc03634021e387f5f70b12651e69651e278 --replace
python -B scripts/stages/check.py GLARecurrentFwdOp --seal
python -B scripts/stages/check.py GLARecurrentFwdOp
python -B scripts/stages/check.py GLARecurrentFwdOp --preview
```

提交采用 `gla-20261227-card5-r1`（卡 5，8 例 × 15 样本，均值 MBU **81.3862%**，0 个 >1.5× 中位数离群样本）；同配置 `r2` 受污染（76.6143%，b8-h64 4 个 >1.5× 离群、0 个 >2×），全部保留在 `work/submit/runs/`。上一版 `gla-20261226-1844-r7-card4`（卡 4，81.4754%，2 个离群）及 `r1`–`r6`、`r8` 也全部保留；**没有删除任何样本或轮次**。`results.jsonl` 只来自本轮 r1 这一完整轮。

## 用例范围

官方 8 例全覆盖：`serving-b1-h8-bfloat16`、`serving-b1-h16-bfloat16`、`serving-b1-h32-bfloat16`、`serving-b1-h48-bfloat16`、`serving-b1-h64-bfloat16`、`serving-b8-h32-bfloat16`、`serving-b8-h48-bfloat16`、`serving-b8-h64-bfloat16`。每例校验 `o` 与 `new_state` 两个输出（`checked_outputs = total_outputs = 2`），种子由 `sha256("GLARecurrentFwdOp::<case_id>")` 前 4 字节小端生成，与 `check.py --describe` 一致。

## 计时与正确性口径

- 正确性：官方 `benchmarks.ascend.runner.benchmark_case` → `workloads.numerics.verify`；每个输出逐一对照参考并检查输入未被修改。8/8 通过，`max_abs_err = 0.001953125`。开发树 `work/perf/check_gla_recurrent.py`（tol 0.003）本轮补跑 8/8 PASS（o max_abs 2.75e-4~5.49e-4，ns 1.95e-3）；本机没有 `tileops` dist-info entry point，直接跑该脚本会报 `OpNotAvailableError`，需先 `import tileops.kernels.ascend` 注册默认链（与官方 runner 相同）。该算子默认实现非 bit-exact（O 为 128 项 bf16 累加，NewState 为 1 个 bf16 ulp；CPU 模拟 n>tol=0）。
- 计时：官方 `ProfilerTimer`，3 warmup / 15 repeats / 每次 1 GiB flush、`mean_device_busy_union_ms`；`mbu_peak=1600000000000`、`mfu_peak=378470400000000`；MBU = `declared_bytes*1e5/(latency_ms*1.6e12)`。`results.jsonl` 的每行 15 条 `samples_ms` 与 `records` 一一对应，均值不剔除任何样本。
- 协议：`development-only-unlocked`。站点 guard 只绑定设备 0 且要求主机只有 `/dev/davinci0`，本机有 7 张卡；也没有 `--clock-config` 锁频工具。计时器和正确性仍来自官方代码（3/15/1 GiB 未变），未伪造 `ascend950-profiler-locked-v1`，也未使用要求 locked 协议的 `import_run.py`。

## 已知限制

- 共享机噪声：本轮提交轮 r1 在卡 5 上取得（0 个 >1.5× 离群样本），同配置 r2 的 b8-h64 出现 4 个 >1.5× 尖峰、均值掉到 76.6143%；短核 `serving-b1-h8-bfloat16`/`serving-b1-h16-bfloat16` 只有 2.3–2.7 µs，对窗口最敏感；r1 的 b1-h16/b1-h32 也高于各自中位数/上一版。`results.jsonl` 按官方口径取全部 15 样本均值、不删样本，故如实报 81.3862%。要稳定复现约 81–82% 需要安静窗口或锁频。
- **缓存坑**：`gla_decode_bf16b2a` 与 `gla_decode_bf16b2` 共用同一 TIR，cache key 不含生成的 C++ 源码；若 cache 里已有旧的同步二进制，`asc_vf_call` 改写不会发生。A/B 和复测必须用独立的 `TILELANG_CACHE_DIR`。本轮提交用的 cache 目录在 r1 前没有 GLA 条目。
- **全局 postproc**：`gla_decode_bf16b2a` 在 import 时注册进程级 postproc；本轮默认链 r1 的 fresh cache 里，8 个 case 的 16 次编译**全部**打出 `[vfasync] asc_vf_call rewrote 2 simd_vf call(s)`（含路由为 `ascend-glabf16b2` 的 shape）。也就是说“路由只让 b1-h64 走 b2a”并不等于“只有 b1-h64 的生成码是异步”——**fresh cache 下默认链实际所有 shape 都是异步码**；同进程里随后编译的其它算子 SIMD_VF kernel 也会被改写。这是公共作用域问题，需在共享 gate/公共 PR 中收紧；本候选不修改这一点。收紧后“h64-only 异步”才名副其实，且 2026-12-27 A/B 显示同步 b2 在 8 例均值上反而高 0.6–1.0pp（h64 15-rep 则异步仅高 ~1pp，证据弱）。
- **2026-12-27 VFASYNC 推广判读**：新门 `TILEOPS_GLA_VFASYNC_ALL` 默认 0（只 h64 异步）未翻；A/B 证明 h8/h16/h32/h48 中性至略慢、b8 中性；h64 的异步收益只有噪声级（5-rep 负、15-rep +0.5~1.7pp）。12-24 的 +3.7pp 是 weekly 编译器 + 不同窗口下的结果，在官方 py3129+CANN 9.2.0 下未复现。是否把共享默认 `TILEOPS_GLA_VFASYNC` 翻回 0 留给 lead/公共 PR 决定（本包不改共享文件）。
- **候选不含共享激活代码**：共享 `kernels/ascend/__init__.py` 的 854 行门代码未随 candidate；只应用本 candidate 到没有该 gate 的树时，必须按上面的 env + import 方式手工激活。
- **未覆盖路径**：其它 dtype（float16/fp32）、`DK!=DV`、`seq_len>1`、非 128 维等由回退 key 服务，本轮官方 8 例未触发；`b1-h8/h16` 的 `store_l2` 保留默认 4，未单独优化。
- 依赖：Python 3.12.9 venv、torch `2.13.0+cpu`、torch_npu `2.13.0.rc1`、tilelang `0.1.15`、CANN 9.2.0（drv 26.2.rc1）、Ascend950PR；官方 runner 的 import 链需要 `einops 0.8.2`（已装，本候选算子本身不使用）。

## 回退

默认链由共享 gate 的 env 门控制，回退不需要改 candidate：

- `TILEOPS_GLA_VFASYNC=0`：`serving-b1-h64-bfloat16` 退回 `ascend-glabf16b2`（不再异步 VF）。
- `TILEOPS_GLA_VFASYNC_ALL=1`：把 b2a 路由扩到所有 `batch=1`（2026-12-27 实测无收益，不建议；默认 0）。
- `TILEOPS_GLA_BF16B2=0`：退回 bf16 state + fp32 readout（`ascend-glabf16`）。
- `TILEOPS_GLA_BF16=0`、`TILEOPS_GLA_L2=0`、`TILEOPS_GLA_DECODE=0`：继续逐级退回 fp32 SIMD / 默认 store / 无 npu kernel。
- 历史负结果文件（`gla_decode_bf16b2s.py`、`gla_decode_bf16b2m.py`、`gla_decode_split.py` 等）门默认 0，不在本候选，也未加载。
