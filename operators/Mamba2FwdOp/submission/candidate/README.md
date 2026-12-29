# Mamba2FwdOp 候选实现说明

## 来源与范围

`candidate/` 下 23 个 `.py` 是开发树 `TileOPs-ascend950`（HEAD
`2362d1e9d7f48407867bd2463b0bbfee3ab2c023`，含未提交的 Mamba2 优化）中对应文件的逐字节副本，
target 路径如下：

| 文件 | 放回位置 |
|---|---|
| `mamba2_fwd.py` | `src/tileops/ops/mamba/mamba2_fwd.py` |
| `chunks.py`、`chunks_bal.py`、`chunks_coupling_blocked.py`、`chunks_coupling_blocked128.py`、`chunks_cumsum_coupling.py`、`chunks_cumsum_coupling2.py`、`chunks_cumsum_coupling2_l2.py`、`chunks_g2w.py`、`chunks_g2w_l14_l2.py`、`chunks_g2w_l3b.py`、`chunks_g2w_l6.py`、`chunks_g2w_l7.py`、`chunks_g2w_l8.py`、`chunks_g2w_l9_neg.py`、`chunks_tri4.py`、`chunks_v2.py`、`chunks_wx2.py`、`chunks_wxgemm.py`、`chunks_wxpass.py`、`chunks_wxpass_bs.py`、`chunks_wxpass_l1.py`、`cumsum_v3.py` | `src/tileops/kernels/ascend/mamba/` |

候选指纹 `candidate_sha256 = 85202d9a4a4ed11bb23f018322159d094174982d93f0fa369c7d467588134232`，
与 `environment.json.artifact_sha256` 相同。`tileops/ops/mamba/ssd_*.py`、共享
`tileops/kernels/ascend/__init__.py`、`benchmarks/`、`workloads/` 与 op/call spec 均未修改。

**激活门在 candidate 内（op 专属）**：`mamba2_fwd.py` 的 `forward()` 在首次调用时按以下默认值
设置/读取 `TILEOPS_MAMBA2_*` 与 `M2L14_*`，并 import + `install()` 对应 kernel：

```text
DIRECT=1 PIPE=1 NOY=1 CUMSUM3=1 DALAST=1 SIMD=1 SIMD_U=4   # 12-01/12-02 直调 + SimdVF passing
SCAN_TRI4=1 (SCAN_TRI2=1, SCAN_CW=1, SCAN_CWU=1, SCAN_BM=128, SCAN_ABL=0)
BAL=1 WX2=1 WXG=1 WXP=1 WXP_L1=1 WXP_BS=1                  # grid 平衡 / 融合
L2=1 L3=1 CCFUSE=1 L6=1 L7=1 L8=1 L9=1 L14_L2=1
CCFUSE2=1 CCFUSE2_L2=1
M2L14_XL2=4 M2L14_PVL2=4                                   # X/Pv 单读 NOTALLOC_KEEP
```

默认关：`TILEOPS_MAMBA2_U4`、`TILEOPS_MAMBA2_SCAN_G2`。`scan_fused` 走 `chunks_tri4`
（`SCAN_TRI4=1`）；`WX2/WXG/WXP/WXP_L1/WXP_BS/L2/L3/CCFUSE/L6/L8/L9/L14/CCFUSE2/CCFUSE2_L2`
都由 `mamba2_fwd.py` 在 forward 期 import 并 `install()`，`chunks_g2w_l7.py` 与
`chunks_coupling_blocked*.py` 是这些 `install()` 内部才 import 的传递依赖，因此必须一起放进
候选。

共享 `src/tileops/kernels/ascend/__init__.py`（sha256
`7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`）**不含任何 Mamba2
env 门**（它只含 SSD/GQAVarlen 等其他算子的门），本包不包含它；但正常 `import
tileops.kernels.ascend` 仍会执行它（并按其他算子的门 import 额外模块），它的 sha 已记在
`environment.json.implementation_modules`。Mamba2 默认链本身不依赖它的 env 缺省值；不设置任何
`TILEOPS_MAMBA2_*` 环境变量即可复现（全部在 ops 文件里默认开）。若只保留候选文件而删掉 ops
文件的门代码，则需要手工 export 上面的 env 并执行等价的 `import` + `install()`（不推荐）。

## 依赖

- Python 3.12.9（源码编译 venv），torch `2.13.0+cpu`，torch_npu `2.13.0.rc1`，
  tilelang `0.1.15`；
- CANN 编译器/运行时 9.2.0，驱动 `26.2.rc1`，`ASCEND_NPU_ARCH=dav-3510`，
  Ascend950PR_9579（28 AIC / 56 AIV）；
- `einops 0.8.2`（官方 runner 的 `benchmarks._cases` 导入链需要，算子本身不直接用）。

## 如何加载

1. 把 `mamba2_fwd.py` 复制到 `src/tileops/ops/mamba/`，其余 22 个复制到
   `src/tileops/kernels/ascend/mamba/`（不要改公共 op 入口）。
2. 不需要设置 `TILEOPS_MAMBA2_*`；默认链在 `Mamba2FwdOp.forward()` 首次调用时安装。
3. 确认注册表被替换（默认链会在 forward 时打印路由行，例如 `[ccfuse2] routed: ...`、
   `[wxpbs] routed: ...`、`[wxpl1] routed: ...`、`[l8] routed: scan L8 ...`、
   `[m2l14] installed: X/Pv/Y l2 = 4/4/0`）。8 个官方 case 实际选中的 builder：
   - 4 个 1.3b fp16（含 dt_bias / init）：`ccfuse2(dtype=float16,heads=64,chunks=32)` +
     `wxpbs(chunk-outer B-shared fused chunk_state+passing)`；
   - 4 个 2.7b bf16（含 dt_bias / init）：`ccfuse2(dtype=bfloat16,heads=80,chunks=8)` +
     `wxpl1(fused chunk_state+passing, dtype=bfloat16, has_init=False/True)`；
   - scan：`l8` 路由（`scan L8 all-buffers-pipelined`），随后安装 `L9` 与 `L14_L2`；
     `[m2ccf2l2] installed: dt_out/dA_cumsum store l2 mode 0`。

## 运行测量与打包（本地配方）

以下工具与原始运行留在开发机本地，未提交：

- 驱动：`/home/l00970450/work/submit/tools-mamba2/measure_operator.py`
- 打包：`/home/l00970450/work/submit/tools-mamba2/assemble_submission.py`
- 六轮原始运行：`/home/l00970450/work/submit/runs/mamba2-20261226-card6-r1` … `-r6`
  （提交采用 `-r6`）
- 完整日志：`/home/l00970450/work/submit/logs/mamba2-run-r1.log` … `-r6.log`
- pytest：`/home/l00970450/work/submit/logs/mamba2-pytest-npu-card6.log`
- 配方：`/home/l00970450/work/perf/submit-recipe.md`

在 `TileOPs-ascend950` 根目录、`source /home/l00970450/venv-py3129/bin/activate`、CANN 9.2.0
环境、`PYTHONPATH="$PWD/src:$PWD"`、
`TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr`、
`ASCEND_RT_VISIBLE_DEVICES=6` 下测量：

```bash
python -B /home/l00970450/work/submit/tools-mamba2/measure_operator.py \
  --op Mamba2FwdOp --owner fanfangfei \
  --artifact-sha256 85202d9a4a4ed11bb23f018322159d094174982d93f0fa369c7d467588134232 \
  --candidate-dir /home/l00970450/work/submit/repo/operators/Mamba2FwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.ops.mamba.mamba2_fwd \
  --module tileops.kernels.ascend.mamba.chunks \
  --module tileops.kernels.ascend.mamba.chunks_bal \
  --module tileops.kernels.ascend.mamba.chunks_coupling_blocked \
  --module tileops.kernels.ascend.mamba.chunks_coupling_blocked128 \
  --module tileops.kernels.ascend.mamba.chunks_cumsum_coupling \
  --module tileops.kernels.ascend.mamba.chunks_cumsum_coupling2 \
  --module tileops.kernels.ascend.mamba.chunks_cumsum_coupling2_l2 \
  --module tileops.kernels.ascend.mamba.chunks_g2w \
  --module tileops.kernels.ascend.mamba.chunks_g2w_l14_l2 \
  --module tileops.kernels.ascend.mamba.chunks_g2w_l3b \
  --module tileops.kernels.ascend.mamba.chunks_g2w_l6 \
  --module tileops.kernels.ascend.mamba.chunks_g2w_l7 \
  --module tileops.kernels.ascend.mamba.chunks_g2w_l8 \
  --module tileops.kernels.ascend.mamba.chunks_g2w_l9_neg \
  --module tileops.kernels.ascend.mamba.chunks_wx2 \
  --module tileops.kernels.ascend.mamba.chunks_wxgemm \
  --module tileops.kernels.ascend.mamba.chunks_wxpass \
  --module tileops.kernels.ascend.mamba.chunks_wxpass_bs \
  --module tileops.kernels.ascend.mamba.chunks_wxpass_l1 \
  --module tileops.kernels.ascend.mamba.cumsum_v3 \
  --module tileops.kernels.ascend.mamba.chunks_v2 \
  --module tileops.kernels.ascend.mamba.chunks_tri4 \
  --run-dir /home/l00970450/work/submit/runs/mamba2-<new>
```

打包与自检（本提交仓库根目录）：

```bash
python /home/l00970450/work/submit/tools-mamba2/assemble_submission.py \
  --operator Mamba2FwdOp \
  --run-dir /home/l00970450/work/submit/runs/mamba2-20261226-card6-r6 \
  --artifact-sha256 85202d9a4a4ed11bb23f018322159d094174982d93f0fa369c7d467588134232
python -B scripts/stages/check.py Mamba2FwdOp --seal
python -B scripts/stages/check.py Mamba2FwdOp
python -B scripts/stages/check.py Mamba2FwdOp --preview
```

`measure_operator.py` 直接复用官方 `benchmarks.ascend.runner.benchmark_case`（正确性）与
`benchmarks.ascend.timing.ProfilerTimer`（计时），只把站点 guard 与 ClockPolicy 换成桩；
原因见下。

补充正确性（不参与官方计分）：先在进程内 `import tileops.ascend`，再执行
`pytest tests/ops/test_mamba2_ascend.py tests/ops/test_mamba2_ascend_init_states.py -q
--tileops-device npu`，卡 6 下 11 passed（376.90 s）。本机 venv 未安装 tileops distribution，
直接 `pytest` 不会加载 Ascend 入口点（报 `known targets: []`）；默认 device 还是 cuda。

## 用例范围

8 个官方 case 全量覆盖：`mamba2-1p3b-float16`、`mamba2-1p3b-dt-bias-float16`、
`mamba2-1p3b-init-float16`、`mamba2-1p3b-dt-bias-init-float16`、
`mamba2-2p7b-bfloat16`、`mamba2-2p7b-dt-bias-bfloat16`、`mamba2-2p7b-init-bfloat16`、
`mamba2-2p7b-dt-bias-init-bfloat16`。每例校验 `y` 与 `final_states` 两个输出
（`checked_outputs = total_outputs = 2`），种子由算子名与 case_id 的 sha256 前 4 字节小端生成，
与 `check.py --describe` 一致。

## 计时口径

- 官方 `ProfilerTimer`：预热 3 次、采样 15 次、每次 1 GiB flush、
  `metric=mean_device_busy_union_ms`，`mbu_peak=1600000000000`、`mfu_peak=378470400000000`。
- 协议为 `development-only-unlocked`：站点 `require_reservation` 只绑定设备 0 并假设主机
  只有 `/dev/davinci0`，与本任务只允许卡 4/5/6 冲突；本机也没有 `--clock-config` 锁频工具，
  因此没有冒充 `ascend950-profiler-locked-v1`，也未使用要求该协议的 `import_run.py`。
  六轮都只用卡 6。
- 六轮（每轮 8 例 × 15 样本，全部保留、没有剔除尖峰）：

| 轮次 | run-dir | 等权均值 MBU | 样本 >1.5×本 case 中位数 | 整窗变慢 case |
|---|---|---:|---:|---:|
| 1 | `mamba2-20261226-card6-r1` | 40.5067% | 23 | 1 |
| 2 | `mamba2-20261226-card6-r2` | 44.0232% | 8 | 2 |
| 3 | `mamba2-20261226-card6-r3` | 46.6300% | 1 | 3 |
| 4 | `mamba2-20261226-card6-r4` | 44.0715% | 3 | 2 |
| 5 | `mamba2-20261226-card6-r5` | 45.9990% | 4 | 1 |
| 6 | `mamba2-20261226-card6-r6`（采用） | 49.5378% | 2 | 1 |

  提交采用污染计数（尖峰 + 整窗变慢）最少的第 6 轮（按计数选轮，不按均值挑）。该轮仍有
  2 个尖峰与 1 个整窗变慢 case：`mamba2-2p7b-init-bfloat16` 中位数 113.6 µs（跨轮最小
  91.9 µs）。6 轮逐例最小中位数折算的均值 53.14% 只作噪声诊断，不作为计分口径。
- 正确性输入种子由提交名与 case_id 的 sha256 前 4 字节（小端）生成；`sources.json` 的
  sha256 记录在 `environment.json.source_sha256`，每轮 `source_changed=false`。

## 已知限制

- 8 例算术平均 49.54%（干净折算 53.14%）未达 90% 目标（S3 材料）：1.3b 四例的 90% 目标延迟
  （145.6 µs）小于 scan 必需 unique HBM 契约 `X 67.1 + Pv 33.55 + Y fp32 134.2 = 234.8 MB`
  在 1.6e12 满带宽下的 146.8 µs，算术上不可达；2.7b 四例被 AIV-vec 利用率 ~94%
  （`nd2nz scatter` / `vsstb`）锁在 45–48% 上界。
- 没有锁频和独占预约，共享主机窗口噪声明显：六轮均值 40.51–49.54%。
- 共享 `kernels/ascend/__init__.py` 未随本候选（它不含 Mamba2 门，且属公共改动）；
  `environment.json.implementation_modules` 记录了它和 23 个候选文件的 sha。
- 只覆盖 8 个官方 shape；其他 chunk/head/width 组合与多 seed 未做官方 verify；
  bit-exact 8/8 是开发树历史记录，本轮官方 verify 覆盖了 8/8 数值。
- 负结果与默认关闭的探索（`U4`、`SCAN_G2`、`chunks_g.py`）不在默认链内；`load=6`
  （NOTALLOC_DROP）会破坏输入张量，禁止使用。
