# PagedKVCacheGatherFwdOp 候选实现说明

## 来源与范围

本候选是开发树 `TileOPs-ascend950` **工作树**（HEAD `2362d1e9d7f48407867bd2463b0bbfee3ab2c023`）中本算子
**默认加载链**的六个模块的逐字节副本，目录结构与 `src/tileops/` 一致。这六个模块相对 HEAD 是**未提交交付**：
4 个 `kernels/ascend/attention/paged_cache_gather*.py` 为新增文件（`git status` 为 `??`），
`kernels/attention/paged_cache_gather.py`（+4 行 `total` 字段）与 `ops/attention/paged_cache_gather.py`（+9 行）为修改；
共享 `kernels/ascend/__init__.py` 也有 824 行新增（门），按 lead 口径不随 candidate。候选 sha 与工作树当前内容一致：

| 候选文件 | 源文件（`src/tileops/`） | sha256 |
|---|---|---|
| `candidate/ops/attention/paged_cache_gather.py` | `ops/attention/paged_cache_gather.py` | `a5986ba73de0fd8a0341683ec879823f5f3b62f62780ade37875d7eaf5ffe6a9` |
| `candidate/kernels/attention/paged_cache_gather.py` | `kernels/attention/paged_cache_gather.py` | `42d648144282f6b1ad61a3556f3b248a528d7940a6d4a872f77f1dc52730de5d` |
| `candidate/kernels/ascend/attention/paged_cache_gather.py` | `kernels/ascend/attention/paged_cache_gather.py` | `0de8183016914525243b1c1dd4d1165166c7f9bae135f6f7ccb3204e6317dc13` |
| `candidate/kernels/ascend/attention/paged_cache_gather_l2.py` | `kernels/ascend/attention/paged_cache_gather_l2.py` | `3f3d93de5cf7784333db5988fe28fc59f23d3ef188cc9233a453758ec047165d` |
| `candidate/kernels/ascend/attention/paged_cache_gather_v3.py` | `kernels/ascend/attention/paged_cache_gather_v3.py` | `f4ae8a68403ab0f7d55abfcce7f12e6e50b82d476047db5b2d25aa9050d35b74` |
| `candidate/kernels/ascend/attention/paged_cache_gather_v4.py` | `kernels/ascend/attention/paged_cache_gather_v4.py` | `8160af4818391d4ad5b253ca39974bb241059f58c728b4a4e3497ca5eb7fdab3` |

多文件组合指纹（`scripts/stages/check.py` 的 `fingerprint()` 算法）为
`9e6e61e2112e984f77413ad78cc90487e1f8b265181f409491a517c7608e6dbe`，与
`environment.json.artifact_sha256`、`submission.json.candidate_sha256` 相同。

默认链：`PagedKVCacheGatherFwdOp.forward`（`ops/attention/paged_cache_gather.py`）在 V3/V4 门开时把
`total=dst.shape[0]` 写进 `PagedKVCacheGatherCall`（`kernels/attention/paged_cache_gather.py`）；
Ascend 注册表同时存在 4 个 key `ascend` / `ascend-pgcgl2` / `ascend-pgcgv3` / `ascend-pgcgv4`，
v4 声明 `preferred_over={"ascend", "ascend-pgcgl2", "ascend-pgcgv3"}`，因此默认路由 **7/7 为
`ascend-pgcgv4`**。base/l2/v3 也被 import（v3/v4 的 `preferred_over` 引用这些 key，`__init__` 的 import
链会加载它们），但不会被选中。本轮只提交上述 6 个文件；没有缓存、二进制、生成码或私有依赖。

**共享文件不在 candidate 内**：打开 V2/V3/V4 门并把它们 import 的 setdefault 代码在
`src/tileops/kernels/ascend/__init__.py`（854 行，同时含 GQAPaged / GQAVarlen / SSD / GLA 等其它算子
的门，属公共改动，另行单独提 PR，不在本提交里）。该文件 sha256 为
`7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`，已通过测量驱动的
`--module tileops.kernels.ascend` 记入 `environment.json.implementation_modules`，**未随 candidate 提交**。

## 复现默认链需要的 env 默认值

`kernels/ascend/__init__.py` L416–L486 的 `os.environ.setdefault` + import 如下（默认值即本轮测量实际值）：

- `TILEOPS_PAGED_KV_CACHE_GATHER` 默认 `1` → import base `paged_cache_gather`（key `ascend`）；
- `TILEOPS_PAGED_KV_CACHE_GATHER_V3` 默认 `1` → import l2 + v3（key `ascend-pgcgl2`、`ascend-pgcgv3`）；
- `TILEOPS_PAGED_KV_CACHE_GATHER_V4` 默认 `1` → import l2 + v3 + v4（key `ascend-pgcgv4`，最终路由）；
- `TILEOPS_PAGED_KV_CACHE_GATHER_V2`（别名 `TILEOPS_PAGED_KV_CACHE_GATHER_L2`）默认 `0`，本链不需要，保持未设置。

本轮 shell 里**没有 export 任何 `TILEOPS_PAGED_*`**：这些默认值由 import `tileops.kernels.ascend`
包初始化时写入（`import` 任意 `tileops.kernels.ascend.*` 子模块都会先执行包 `__init__.py`）。`total` 的另一半在
`ops/attention/paged_cache_gather.py`：仅当 V3 或 V4 门为 1 时传 `total=dst.shape[0]`，否则传 0。
若把 V3/V4 显式置 0，默认路由回到 base（旧口径约 72%），就不是本候选的结果。

单应用 candidate 时（例如把 6 个文件按相对路径拷到一个干净的 `TileOPs-ascend950/src/tileops/`）
先设 env、再 import 对应模块即可复现（本机 venv **没有安装 tileops dist**、没有 entry-point 元数据，
所以测量驱动用 `--module` 显式 import；正式安装环境由 `pyproject.toml` 的
`project.entry-points."tileops.backends"` 的 `ascend950 = tileops.ascend` 自动完成同样的包初始化）：

```bash
export TILEOPS_PAGED_KV_CACHE_GATHER=1
export TILEOPS_PAGED_KV_CACHE_GATHER_V3=1
export TILEOPS_PAGED_KV_CACHE_GATHER_V4=1
python - <<'PY'
import tileops.kernels.ascend
from tileops.backend.registry import REGISTERED_KERNEL_TYPES as R
print(sorted(R["PagedKVCacheGatherFwdOp"]))
# ['ascend', 'ascend-pgcgl2', 'ascend-pgcgv3', 'ascend-pgcgv4']；v4 preferred_over 覆盖其余三者
PY
```

注意：`TILEOPS_PAGED_KV_CACHE_GATHER=0` 会完全不加载 NPU 实现（回退到通用 kernel，本轮未测）；
本候选的 7 个 case 不依赖该回退。

## 依赖

- Python 3.12.9（源码编译的 venv），torch `2.13.0+cpu`，torch_npu `2.13.0.rc1`，tilelang `0.1.15`；
- CANN 编译器/运行时 9.2.0，驱动 `26.2.rc1`，`ASCEND_NPU_ARCH=dav-3510`，Ascend950PR（56 vector cores）；
- `einops 0.8.2`：官方 runner 的 `benchmarks._cases` 导入链需要；算子本身不直接使用；
- 无新增第三方依赖；候选源码只 import `torch`、`tilelang`、`tileops`。

## 如何加载 / 验证实际加载的是候选

在 `TileOPs-ascend950` 工作副本根目录：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_RT_VISIBLE_DEVICES=4        # 只允许 4/5/6
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
export PYTHONPATH="$PWD/src:$PWD"
# 核对 6 个实现文件与 candidate 的 sha256 一致（见上表）；必要时把 candidate 覆盖回 src 对应路径。
python -c "import tileops.kernels.ascend.attention.paged_cache_gather_v4 as m, hashlib; \
print(m.__file__, hashlib.sha256(open(m.__file__, 'rb').read()).hexdigest())"
```

手工核对 6 个路径的 sha256：`ops/attention/paged_cache_gather.py`、`kernels/attention/paged_cache_gather.py`、
`kernels/ascend/attention/paged_cache_gather{,_l2,_v3,_v4}.py` 应与上表逐一相同。依赖文件
`kernels/ascend/__init__.py` 的 sha 应等于环境里记录的 `7512e4a8…9885`（该共享文件由 PR 单独更新）。

## 运行测量与复核（本地配方）

本轮实际使用的驱动与打包脚本在开发机本地（未提交）：

- `/home/l00970450/work/submit/tools-paged/measure_operator.py`（从共享 `tools/measure_operator.py` 复制后仅加了下面所述的两条 FP8 参考 workaround）
- `/home/l00970450/work/submit/tools-paged/assemble_submission.py`
- 原始运行目录：`/home/l00970450/work/submit/runs/paged-20261226-1832-card4-r1b/`、`...-1835-card4-r2/`、`...-1839-card4-r3/`
- 配方文档：`/home/l00970450/work/perf/submit-recipe.md`（§10 是本算子的差异点）

测量命令（在 `TileOPs-ascend950` 根目录、上述环境、`ASCEND_RT_VISIBLE_DEVICES=4`）：

```bash
python /home/l00970450/work/submit/tools-paged/measure_operator.py \
  --op PagedKVCacheGatherFwdOp --owner fanfangfei \
  --artifact-sha256 9e6e61e2112e984f77413ad78cc90487e1f8b265181f409491a517c7608e6dbe \
  --candidate-dir /home/l00970450/work/submit/repo/operators/PagedKVCacheGatherFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.ops.attention.paged_cache_gather \
  --module tileops.kernels.attention.paged_cache_gather \
  --module tileops.kernels.ascend.attention.paged_cache_gather \
  --module tileops.kernels.ascend.attention.paged_cache_gather_l2 \
  --module tileops.kernels.ascend.attention.paged_cache_gather_v3 \
  --module tileops.kernels.ascend.attention.paged_cache_gather_v4 \
  --note "<FP8 reference workaround 说明，见下>" \
  --run-dir /home/l00970450/work/submit/runs/paged-<new>
```

`--module tileops.kernels.ascend` 只用于把共享 `__init__.py` 的 sha 记进
`environment.json.implementation_modules`，它不在 candidate/ 里；`--module` 导入会执行包初始化，
因此默认 env 门和 4 个 key 都自动注册。驱动会校验 candidate/ 每个非 `.md` 文件的 sha 都等于某个被
`--module` 导入模块的 sha（`--candidate-dir` 支持多文件指纹）。

打包与自检（在本提交仓库根目录）：

```bash
python /home/l00970450/work/submit/tools-paged/assemble_submission.py \
  --operator PagedKVCacheGatherFwdOp --run-dir /home/l00970450/work/submit/runs/paged-<selected> \
  --artifact-sha256 9e6e61e2112e984f77413ad78cc90487e1f8b265181f409491a517c7608e6dbe --replace
python -B scripts/stages/check.py PagedKVCacheGatherFwdOp --seal
python -B scripts/stages/check.py PagedKVCacheGatherFwdOp --preview
```

### 本机 torch_npu 的 FP8 限制与参考 workaround（只改本地驱动，未改开发树）

官方 verify 在本机对两个 FP8 case（`ds-v3-chunk-fp8-float8_e4m3fn-bfloat16`、
`mla-chunk-fp8-fp16-float8_e4m3fn-float16`）会因 torch_npu 不支持 `float8_e4m3fn` 的两个算子而报错：

1. `workloads/attention/paged_cache_gather.py::ref_program` 的 `cache.flatten(0,1)[torch.cat(slots)]`
   走 aclnnIndex，报 `Tensor self not implemented for DT_FLOAT8_E4M3FN`；
2. `workloads/numerics.py::_unchanged` 的输入保持检查用 `torch.testing.assert_close`（aclnnIsClose），
   同样不支持 float8。

`tools-paged/measure_operator.py` 仅对 `PagedKVCacheGatherFwdOp` 加了两条**数值等价**的局部桩：
FP8 参考索引用 `cache.view(torch.uint8)` 位视图做同一索引再 view 回 `float8_e4m3fn`；输入保持检查对 FP8
用 `torch.equal` 比较 uint8 位视图。容差仍是官方的 `Exact(rtol=0, atol=0)`，且两条 workaround 已与
**原始参考实现移到 CPU 后的结果逐 bit 对拍**（两个 FP8 case 均 `torch.equal == True`，maxdiff 0）。
原始运行目录 `paged-20261226-1832-card4-r1` 与 `paged-20261226-1836-card4-r1` 保留了未打第二条桩时的失败记录；开发树与共享文件均未修改。
正式 runner 在这个 venv 上跑 FP8 两例需要同样的修复（建议在共享 tree 补类似已有的 NPU complex 分支）。
raw run 的 `environment.json.note` 也写了这两条。

## 用例范围

官方 7 例全覆盖（默认路由 `ascend-pgcgv4`）：

| case | T_q | 路由/tile（v4 默认选择） |
|---|---:|---|
| `ds-v3-chunk-fp8-float8_e4m3fn-bfloat16` | 131072 | rows=56 单缓冲，load/store 4/0，FP8→bf16 反量化 |
| `ds-v3-mixed-bfloat16` | 129024 | rows=64 双缓冲，load/store 4/0 |
| `llama-70b-cp-bfloat16` | 32768 | rows=32 双缓冲，load/store 4/0，带 `seq_starts` |
| `llama-cp-unaligned-bfloat16` | 1024 | 中等 total 路由：rows=16、blocks=32、load/store 4/0 |
| `mla-b256-bfloat16` | 131072 | rows=64 双缓冲，load/store 4/0，batch=512 |
| `mla-chunk-fp8-fp16-float8_e4m3fn-float16` | 8192 | rows=56 单缓冲，load/store 4/0，FP8→fp16 反量化 |
| `mla-small-float16` | 31 | 小 total 路由：rows=8、blocks=4、load/store 0/4；fp16 cache |

每例都校验写出的 `dst` 一个输出（`checked_outputs = total_outputs = 1`），`max_abs_err = 0.0`（Exact）。
覆盖了 bf16/fp16/fp8 cache、out_dtype None/fp16/bf16、带/不带 `seq_starts`、有/无 `scale`。
未覆盖：`row_width` 不是 32B 对齐的 burst 回退路径、非连续 `dst` 的 staging+copy 路径（7 个 manifest case 都连续）、
`out_dtype` 与 cache dtype 不匹配的合法组合以外的拒绝路径（这些由 `refusal` 处理）。

## 计时口径

- 官方 `benchmarks.ascend.timing.ProfilerTimer`：预热 3 次、采样 15 次、每次 1 GiB flush（官方 flush kernel）、
  `mean_device_busy_union_ms`（ffts 设备忙碌区间并集的算术平均），`mbu_peak=1600000000000`、
  `mfu_peak=378470400000000`；正确性走官方 `benchmarks.ascend.runner.benchmark_case` →
  `workloads.numerics.verify`；
- 本轮 protocol 为 `development-only-unlocked`：站点 `require_reservation` 只绑定设备 0 且要求主机只有
  `/dev/davinci0`，与本任务只用卡 4 冲突；本机也没有 `--clock-config` 锁频工具，因此没有写
  `ascend950-profiler-locked-v1`；
- 共 3 个完整轮（卡 4，不同时间窗）全部保留，未删样本；每轮 7 例 × 15 样本。按「单样本 > 1.5× 本
  case 中位数」的污染计数选提交轮，具体轮次/均值/逐例数见 `experience.md` 的「实测结果」；
- 正确性输入种子由 `sha256("PagedKVCacheGatherFwdOp::<case_id>")` 前 4 字节小端生成，与
  `check.py --describe` 的 `seed` 一致（7 例全 measured，`seed` 逐例核对）。

## 已知限制

- 共享主机窗口噪声：3 轮都有 4 个左右尖峰（例如一轮 `ds-v3-mixed-bfloat16` 的 4 个样本约为中位数的
  1.5–2.3×）；没有锁频/独占，均值受窗口影响约 ±2 pp；
- `mla-small-float16`（31 行）受发射地板限制，约 2.6–2.8 µs、MBU 仅约 1.6%，是 7 例均值的最大拖累；
  `llama-cp-unaligned-bfloat16`（1024 行）约 4.3 µs / 60%，已高于空 kernel 地板（grid=56 时 1.54 µs）
  且接近同字节 torch copy 4.01 µs，为历史记录里明确的不可达方向；
- 两个 FP8 例的官方 verify 在本机需要上述本地驱动的位视图 workaround；共享 tree 的 reference 尚未修；
- candidate 不带共享 `kernels/ascend/__init__.py`，单应用时需按本节手工设 3 个 env 并 import（或等共享
  PR 落地）；`TILEOPS_PAGED_KV_CACHE_GATHER=0` 会移除 NPU kernel，不在本轮验收范围；
- 未做锁频窗口的同窗 A/B/A（V3 vs V4）；本轮只验证默认链（V4）与 7/7 exact。回退到 V3 只需把
  `TILEOPS_PAGED_KV_CACHE_GATHER_V4=0`（旧口径 114.83%，低于当前默认），回到 base 把 V3/V4 都置 0。
