# SSDStatePassingFwdOp 候选实现说明

## 来源与范围

`candidate/` 下的 14 个 `ssd_passing_*.py` 是开发树 `TileOPs-ascend950`（HEAD
`2362d1e9d7f48407867bd2463b0bbfee3ab2c023`，含未提交的 SSD 优化）中
`src/tileops/kernels/ascend/mamba/` 对应文件的逐字节副本：

```text
ssd_passing_l2.py          ssd_passing_l2ld.py
ssd_passing_route.py       ssd_passing_simd.py
ssd_passing_simd_l2.py     ssd_passing_simd_l2ld.py
ssd_passing_simd_mh_l2.py  ssd_passing_simd_mh_l2e.py
ssd_passing_simd_mh_l2ld.py ssd_passing_simd_mh_l2s.py
ssd_passing_simd_pipe_l2.py ssd_passing_tuned.py
ssd_passing_tuned_l2.py    ssd_passing_tuned_l2ld.py
```

候选指纹 `candidate_sha256 = 6cbc0d08eb7e08e5358bfbf80c8b00b03dc87aa2d267e73791eea1a8fb4c5a8b`，
与 `environment.json.artifact_sha256` 相同。`tileops/ops/mamba/ssd_state_passing.py`、
`tileops/kernels/mamba/ssd_state_passing.py`、`scans.py`、`chunks.py` 与公共接口均未修改。

**激活门不在 candidate 内**：默认链的 `TILEOPS_SSD_*` setdefault、14 个模块的 import 和
`ssd_passing_route.install()` 位于共享文件 `src/tileops/kernels/ascend/__init__.py`。该文件同时
门控 GQAVarlen/GQAPaged/GLA 等其他算子，属于公共改动，本包不包含，需单独评审并合入；它的
sha256 为 `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`，已记录在
`environment.json.implementation_modules["tileops.kernels.ascend"]`。

## 依赖

- Python 3.12.9（源码编译 venv），torch `2.13.0+cpu`，torch_npu `2.13.0.rc1`，
  tilelang `0.1.15`；
- CANN 编译器/运行时 9.2.0，驱动 `26.2.rc1`，`ASCEND_NPU_ARCH=dav-3510`，
  Ascend950PR_9579（56 vector cores）；
- `einops 0.8.2`（官方 runner 的 `benchmarks._cases` 导入链需要，算子本身不直接用）。

## 如何加载

1. 把 `candidate/*.py` 复制到 `TileOPs-ascend950/src/tileops/kernels/ascend/mamba/`
   （不要改公共 op 入口）。
2. 共享门文件存在时，默认链会按以下默认值自动激活（手动 export 用于门被关闭或被移除的树）：

```bash
export TILEOPS_SSD_PASSING_V2=1
export TILEOPS_SSD_PASSING_ROUTE=1
export TILEOPS_SSD_L2=1
export TILEOPS_SSD_L2_MH=1
export TILEOPS_SSD_L2_TUNED=1
export TILEOPS_SSD_LOAD=1
export TILEOPS_SSD_L2_FLATBLK=1
export TILEOPS_SSD_LOAD_L2=4
export TILEOPS_SSD_LOAD_STORE=0
```

   其余门保持默认：`TILEOPS_SSD_PASSING_SIMD=1`、`TILEOPS_SSD_PASSING_SIMD_MAXCHUNKS=16`、
   `TILEOPS_SSD_PASSING_FASTEXP=0`、`TILEOPS_SSD_EXP=0`、`TILEOPS_SSD_SLAB=0`、
   `TILEOPS_SSD_L2_PIPE=0`。
3. 若树中没有共享 `kernels/ascend/__init__.py` 的门，设好上面的 env 后还需要显式执行
   与共享门等价的两步（`scans.py` 仍注册基线 `ascend`，`install()` 把它换成 route kernel）：

```python
import tileops.kernels.ascend.mamba.ssd_passing_route as route
route.install()
import tileops.kernels.ascend.mamba.ssd_passing_l2       # 注册 ascend-ssdl2
import tileops.kernels.ascend.mamba.ssd_passing_l2ld     # 注册 ascend-ssdl2ld
```

   在装有共享门的开发树里，正常 `import tileops.kernels.ascend` 已完成这些 import 与
   `route.install()`，无需手工调用。
4. 确认注册表有 3 个 key，selected 实现由 `[ssd-route] ... impl=` 日志可见：

```python
from tileops.backend import registry
sorted(registry.REGISTERED_KERNEL_TYPES["SSDStatePassingFwdOp"])
# ['ascend', 'ascend-ssdl2', 'ascend-ssdl2ld']
```

默认 env 下 6 个官方 case 实际选中的 builder（来自本轮运行日志）：

- 4 个 1p3b fp16/bf16（含 init）：先由 route 打印 `ssd_passing_simd(blocks=32,fast_exp=0)`，
  L2 多 head 包装器替换为 `ssd_passing_simd_mh_l2(blocks=32,fast_exp=1)`；
- `mamba2-1p3b-flat-float32`：`ssd_passing_simd_mh_l2ld(blocks=256,fast_exp=0,load=4,store=0)`；
- `mamba2-2p7b-float16`：`ssd_passing_tuned_l2ld(tile=512,depth=32,blocks=40,load=4,store=0)`。

候选包含的 `ssd_passing_simd_mh_l2e.py`、`ssd_passing_simd_mh_l2s.py`、
`ssd_passing_simd_pipe_l2.py` 会被 L2 包装器无条件 import，但默认门（`SSD_EXP=0`、
`SSD_SLAB=0`、`SSD_L2_PIPE=0`）下不参与执行，保留作已测负结果的证据。

## 运行测量与打包（本地配方）

以下工具与原始运行留在开发机本地，未提交：

- 驱动：`/home/l00970450/work/submit/tools-ssd/measure_operator.py`
- 打包：`/home/l00970450/work/submit/tools-ssd/assemble_submission.py`
- 三轮原始运行：`/home/l00970450/work/submit/runs/ssd-20261226-1838-card6-r1/`、
  `ssd-20261226-1852-card6-r2/`（提交采用）、`ssd-20261226-1832-card6-r3/`
- 完整日志：`/home/l00970450/work/submit/logs/ssd-run-r1.log`、`ssd-run-r2.log`、`ssd-run-r3.log`
- 配方：`/home/l00970450/work/perf/submit-recipe.md`

在 `TileOPs-ascend950` 根目录、`source /home/l00970450/venv-py3129/bin/activate`、CANN 9.2.0
环境、`PYTHONPATH="$PWD/src:$PWD"`、`TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr`、
`ASCEND_RT_VISIBLE_DEVICES=6` 下测量：

```bash
python -B /home/l00970450/work/submit/tools-ssd/measure_operator.py \
  --op SSDStatePassingFwdOp --owner fanfangfei \
  --artifact-sha256 6cbc0d08eb7e08e5358bfbf80c8b00b03dc87aa2d267e73791eea1a8fb4c5a8b \
  --candidate-dir /home/l00970450/work/submit/repo/operators/SSDStatePassingFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.mamba.ssd_passing_route \
  --module tileops.kernels.ascend.mamba.ssd_passing_l2 \
  --module tileops.kernels.ascend.mamba.ssd_passing_l2ld \
  --module tileops.kernels.ascend.mamba.ssd_passing_simd \
  --module tileops.kernels.ascend.mamba.ssd_passing_simd_l2 \
  --module tileops.kernels.ascend.mamba.ssd_passing_simd_l2ld \
  --module tileops.kernels.ascend.mamba.ssd_passing_simd_mh_l2 \
  --module tileops.kernels.ascend.mamba.ssd_passing_simd_mh_l2e \
  --module tileops.kernels.ascend.mamba.ssd_passing_simd_mh_l2ld \
  --module tileops.kernels.ascend.mamba.ssd_passing_simd_mh_l2s \
  --module tileops.kernels.ascend.mamba.ssd_passing_simd_pipe_l2 \
  --module tileops.kernels.ascend.mamba.ssd_passing_tuned \
  --module tileops.kernels.ascend.mamba.ssd_passing_tuned_l2 \
  --module tileops.kernels.ascend.mamba.ssd_passing_tuned_l2ld \
  --run-dir /home/l00970450/work/submit/runs/ssd-<new>
```

打包与自检（本提交仓库根目录）：

```bash
python /home/l00970450/work/submit/tools-ssd/assemble_submission.py \
  --operator SSDStatePassingFwdOp \
  --run-dir /home/l00970450/work/submit/runs/ssd-20261226-1852-card6-r2 \
  --artifact-sha256 6cbc0d08eb7e08e5358bfbf80c8b00b03dc87aa2d267e73791eea1a8fb4c5a8b
python -B scripts/stages/check.py SSDStatePassingFwdOp --seal
python -B scripts/stages/check.py SSDStatePassingFwdOp
python -B scripts/stages/check.py SSDStatePassingFwdOp --preview
```

`measure_operator.py` 直接复用官方 `benchmarks.ascend.runner.benchmark_case`（正确性）与
`benchmarks.ascend.timing.ProfilerTimer`（计时），只把站点 guard 与 ClockPolicy 换成桩；
原因见下。

## 用例范围

6 个官方 case 全量覆盖：`mamba2-1p3b-bfloat16`、`mamba2-1p3b-float16`、
`mamba2-1p3b-init-bfloat16`、`mamba2-1p3b-init-float16`、
`mamba2-1p3b-flat-float32`、`mamba2-2p7b-float16`。每例校验 `prev_states` 与
`final_states` 两个输出（`checked_outputs = total_outputs = 2`），种子由算子名与 case_id 的
sha256 前 4 字节小端生成，与 `check.py --describe` 一致。

补充验证（不参与官方计分）：同样环境、卡 6 下，先在进程内 `import tileops.ascend`，再执行
`pytest tests/ops/test_mamba.py -k state_passing --tileops-device npu`，8 passed（覆盖
batch 1/2、num_chunks 2/4/16、d_state 32/64 与 8192 宽状态）。本机 venv 未安装 tileops
distribution，直接运行 `pytest` 不会加载 Ascend 入口点；默认 device 仍是 cuda，两个条件都要
显式处理。

## 计时口径

- 官方 `ProfilerTimer`：预热 3 次、采样 15 次、每次 1 GiB flush、
  `metric=mean_device_busy_union_ms`，`mbu_peak=1600000000000`、`mfu_peak=378470400000000`。
- 协议为 `development-only-unlocked`：站点 `require_reservation` 只绑定设备 0 并假设主机
  只有 `/dev/davinci0`，与本任务只允许卡 4/5/6 冲突；本机也没有 `--clock-config` 锁频工具，
  因此没有冒充 `ascend950-profiler-locked-v1`，也未使用要求该协议的 `import_run.py`。
  三轮都只用卡 6。
- 三轮（每轮 6 例 × 15 样本，全部保留、没有剔除尖峰）：

| 轮次 | run-dir | 等权均值 MBU | 样本 >1.5×本 case 中位数 |
|---|---|---:|---:|
| 1 | `ssd-20261226-1838-card6-r1` | 55.3243% | 8 |
| 2 | `ssd-20261226-1852-card6-r2`（采用） | 63.4488% | 2 |
| 3 | `ssd-20261226-1832-card6-r3` | 59.9929% | 3 |

  提交采用污染计数最少的第 2 轮（按计数选轮，不按均值挑）。该轮仍有 2 个尖峰：
  `mamba2-2p7b-float16` 均值 6.857 µs / 中位数 6.424 µs，`mamba2-1p3b-init-bfloat16`
  均值 3.073 µs / 中位数 2.368 µs（单个 ~7× 样本）。同 15 条样本按 case 中位数折算的
  均值 66.28% 只作噪声诊断，不作为计分口径。
- 正确性输入种子由提交名与 case_id 的 sha256 前 4 字节（小端）生成；`sources.json` 的
  sha256 记录在 `environment.json.source_sha256`，每轮 `source_changed=false`。

## 已知限制

- 6 例算术平均 63.45% 未达 90% 目标（S3 材料）：4 个 1p3b 用例受空 kernel 地板（同尺寸
  grid=32 实测 1.23 µs）与「载入 0.47 + SimdVF 0.59 + 写回 0.35 µs」三段数据相关串行锁死，
  90% 目标延迟 0.579 µs 小于地板本身；2p7b（144.86%）与 flat（148.99%）已超过只读带宽墙。
- 没有锁频和独占预约，共享主机窗口噪声明显：三轮均值 55.32% / 63.45% / 59.99% 的差异主要
  来自 1p3b 的 2–3 µs 小样本与 2p7b/flat 的长尾尖峰。
- 共享门文件未随本候选；只应用 `candidate/` 而不设 env/共享门时这 14 个模块不会生效。
- 只覆盖 6 个官方 shape；其他 chunk/head/width 组合与多 seed 未做官方 verify。
- 负结果保留为默认关闭的门：`TILEOPS_SSD_EXP`、`TILEOPS_SSD_SLAB`、`TILEOPS_SSD_L2_PIPE`；
  `load=6`（NOTALLOC_DROP）会破坏输入张量，禁止使用。
