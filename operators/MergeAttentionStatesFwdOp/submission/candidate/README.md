# MergeAttentionStatesFwdOp 候选实现说明

## 来源与范围

`candidate/merge_attention_states.py` 是开发树 `TileOPs-ascend950`（HEAD `2362d1e9d7f48407867bd2463b0bbfee3ab2c023`）中
`src/tileops/kernels/ascend/attention/merge_attention_states.py` 的逐字节副本，sha256 为
`95e8ff05ca051c0cf6b62373e64e5b9e3d27cd5adbd33a2bdcb9a4a0ec68bc84`，与本包的
`environment.json.artifact_sha256` 相同。本轮只提交这一份默认 kernel：公共入口
`tileops.ops.attention.merge_states.MergeAttentionStatesFwdOp`、call spec 与 registry 均未修改。

开发树里另有 `merge_attention_states_cache.py`、`_l2.py`、`_v2.py`、`_v3.py` 四个 env 门镜像
（`TILEOPS_MERGE_STATES_IMPL` 选择），它们**不在本候选内**，本轮测量也没有加载（该环境变量未设置）。
因此候选不包含缓存/二进制文件、公共改动或私有依赖。

## 依赖

- Python 3.12.9（源码编译的 venv），torch `2.13.0+cpu`，torch_npu `2.13.0.rc1`，tilelang `0.1.15`；
- CANN 编译器与运行时 9.2.0，驱动 `26.2.rc1`，`ASCEND_NPU_ARCH=dav-3510`，Ascend950PR（56 vector cores）；
- `einops 0.8.2`：官方 runner 的 `benchmarks._cases` 导入链需要它；本轮仅为启动官方 runner 补装，算子本身不直接使用。

## 如何加载

在 `TileOPs-ascend950` 的一个工作副本里：

1. 核对本地实现的 sha256 与候选一致：
   `sha256sum src/tileops/kernels/ascend/attention/merge_attention_states.py`
2. 如不一致，把 `candidate/merge_attention_states.py` 覆盖到该路径（不要改公共 op 入口）。
3. 在仓库根目录设置环境并确认实际导入路径：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_RT_VISIBLE_DEVICES=4        # 只允许 4/5/6
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
export PYTHONPATH="$PWD/src:$PWD"
python -c "import tileops.kernels.ascend.attention.merge_attention_states as m, hashlib; \
print(m.__file__, hashlib.sha256(open(m.__file__, 'rb').read()).hexdigest())"
```

## 运行测量与复核（本地配方）

本轮实际使用的驱动与打包脚本在开发机本地（未提交）：

- `/home/l00970450/work/submit/tools/measure_operator.py`
- `/home/l00970450/work/submit/tools/assemble_submission.py`
- 原始运行目录：`/home/l00970450/work/submit/runs/merge-20261226-1822-card4/`
- 配方文档：`/home/l00970450/work/perf/submit-recipe.md`

测量命令（在 `TileOPs-ascend950` 根目录、上述环境、`ASCEND_RT_VISIBLE_DEVICES` 为 4/5/6）：

```bash
python /home/l00970450/work/submit/tools/measure_operator.py \
  --op MergeAttentionStatesFwdOp --owner fanfangfei \
  --artifact-sha256 95e8ff05ca051c0cf6b62373e64e5b9e3d27cd5adbd33a2bdcb9a4a0ec68bc84 \
  --module tileops.kernels.ascend.attention.merge_attention_states \
  --run-dir /home/l00970450/work/submit/runs/merge-<new>
```

打包与自检（在本提交仓库根目录）：

```bash
python /home/l00970450/work/submit/tools/assemble_submission.py \
  --operator MergeAttentionStatesFwdOp \
  --run-dir /home/l00970450/work/submit/runs/merge-<new> \
  --artifact-sha256 95e8ff05ca051c0cf6b62373e64e5b9e3d27cd5adbd33a2bdcb9a4a0ec68bc84 \
  --replace
python -B scripts/stages/check.py MergeAttentionStatesFwdOp --seal
python -B scripts/stages/check.py MergeAttentionStatesFwdOp --preview
```

`measure_operator.py` 直接复用官方 `benchmarks.ascend.runner.benchmark_case`（正确性）与
`benchmarks.ascend.timing.ProfilerTimer`（计时），只把站点 guard 与 ClockPolicy 换成桩；原因与
protocol 说明见下。

## 用例范围

官方 5 例全覆盖：`ds-v3-chunked-prefill-bfloat16`、`ds-v3-chunked-prefill-float16`、
`llama-70b-cascade-bfloat16`、`qwen3-235b-dcp-bfloat16`、`qwen3-235b-dcp-ragged-float16`。
每例都校验 `v` 与 `s` 两个输出（`checked_outputs = total_outputs = 2`）。

## 计时口径

- 官方 `ProfilerTimer`：预热 3 次、采样 15 次、每次 1 GiB flush、`mean_device_busy_union_ms`
  （ffts 设备忙碌区间并集的算术平均），`mbu_peak=1600000000000`、`mfu_peak=378470400000000`；
- 本轮 protocol 为 `development-only-unlocked`：站点 `require_reservation` 只绑定设备 0 且要求
  主机只有 `/dev/davinci0`，与本任务只允许 4/5/6 卡冲突；同时本机没有 `--clock-config` 锁频工具，
  因此没有伪装成 `ascend950-profiler-locked-v1`，也未使用要求该协议的 `import_run.py`；
- 原始轮次全部保留：卡 5 轮 112.64%、卡 6 轮 112.23%、卡 4 轮 115.34%（提交轮）。三次都保留
  全部 15 条样本，没有删除尖峰；提交轮是按「样本 >1.5×本 case 中位数」污染计数最少（4/3/2）选出的。
- 正确性输入种子由提交名和 case_id 的 sha256 前 4 字节（小端）生成，与 `check.py --describe` 一致。

## 已知限制

- 没有锁频和独占预约，均值受共享主机窗口噪声影响；提交轮 `llama-70b-cascade-bfloat16` 的均值
  （100.27 µs）高于中位数（90.61 µs）。
- `qwen3-235b-dcp-bfloat16` 仅约 8 µs，固定开销占比高，是 5 例中最不稳的一个；另一轮曾因
  2.16× 尖峰只到 79.82%。
- `dim % 128 != 0` 与 LSE-only 路径仍是 v2/旧 SIMT 实现，本轮 5 个 case 未触发，需要单独补测。
