# MLAKVCacheWriteFwdOp 候选实现说明

## 来源与范围

本候选是开发树 `TileOPs-ascend950` **工作树**（HEAD `2362d1e9d7f48407867bd2463b0bbfee3ab2c023`）中本算子
**默认加载链**的五个模块，目录结构与 `src/tileops/` 一致。其中三个 Ascend 文件相对 HEAD 是**未提交新增**
（`git status` 为 `??`）：`kernels/ascend/attention/mla_kv_cache_write.py`（16-bit/FP8 base）、
`..._fp8_simd.py`（FP8 元素级 SimdVF）、`..._fp8_fastdiv.py`（硬件快除 + step 级 exact 回退）；
`ops/attention/mla_cache_write.py` 与 `kernels/attention/mla_cache_write.py` 是 HEAD 已有的公共 wrapper（本轮未改）。
工作树里还有未被默认链 import 的 `..._fp8_rope2d.py`（门默认 0，见下），**不在 candidate 内**。

| 候选文件 | 源文件（`src/tileops/`） | sha256 |
|---|---|---|
| `candidate/ops/attention/mla_cache_write.py` | `ops/attention/mla_cache_write.py` | `c7fe711f3cba70b44ab8b9d51775976b61939c65d42c7ee220cce8eba11f4f03` |
| `candidate/kernels/attention/mla_cache_write.py` | `kernels/attention/mla_cache_write.py` | `b1aeeeb84b173d5b791aac8f20d4dba419595dbf36c53c667c2d5625ed000564` |
| `candidate/kernels/ascend/attention/mla_kv_cache_write.py` | `kernels/ascend/attention/mla_kv_cache_write.py` | `eb787fe9955f54fd3c0f9087a8c34e7d59100a8c520e01d394965c0eb467f558` |
| `candidate/kernels/ascend/attention/mla_kv_cache_write_fp8_simd.py` | `kernels/ascend/attention/mla_kv_cache_write_fp8_simd.py` | `701c2e8eaf1746a2b7622cb973af48b0fe6bd0a1d3a4a354c8c24df31d2a3d8d` |
| `candidate/kernels/ascend/attention/mla_kv_cache_write_fp8_fastdiv.py` | `kernels/ascend/attention/mla_kv_cache_write_fp8_fastdiv.py` | `09d85041ef402281158d3b2161704a9ed441ea4604bb45e9381f15ee39faaa82` |

多文件组合指纹（`scripts/stages/check.py` 的 `fingerprint()` 算法）为
`3857fe74aba7b7feca8701b45ca971f181c84b2c6f56d75c43d63e9699b7734d`，与
`environment.json.artifact_sha256`、`submission.json.candidate_sha256` 相同。

**共享文件不在 candidate 内**：打开 FP8 两层门并 import 它们的 `setdefault` 代码在
`src/tileops/kernels/ascend/__init__.py`（sha256 `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`，
混有 GQA/SSD/GLA/Mamba2 等其它算子的门，属公共改动，另行单独提 PR）。该文件通过测量驱动的
`--module tileops.kernels.ascend` 记入 `environment.json.implementation_modules`，**未随 candidate 提交**。
同文件里 `TILEOPS_MLA_FP8_ROPE2D` 仍为默认 0，因此 rope2d 模块既不 import 也不参与本轮测量。

默认注册表共有 3 个 key：`ascend`（base，16-bit 与未对齐 FP8）、`ascend-mla-fp8-simd`（`preferred_over={"ascend"}`）、
`ascend-mla-fp8-fastdiv`（`preferred_over={"ascend", "ascend-mla-fp8-simd"}`，只接 FP8 cache 且
`latent_dim % 64 == 0 and rope_dim % 64 == 0` 的调用）。6 个官方 case 的路由：

- 4 个非 FP8 case（decode、两个 prefill、kimi-k2-rope）→ `ascend`（base；simd/fastdiv 的 `refusal` 拒绝非 FP8）；
- 2 个 FP8 case（`ds-v3-fp8-rope-...`、`odd-tokens-neox-fp8-...`）→ `ascend-mla-fp8-fastdiv`（DC=512、PE=64 都是 64 的倍数）。

## 复现默认链需要的 env 默认值

本轮 shell **没有 export 任何 `TILEOPS_MLA_*` / `TILEOPS_W4_MLA_*` / `TILEOPS_VECA_MLA_*`**；默认值来自共享
`kernels/ascend/__init__.py` 的 `setdefault` 与 base kernel 的常量：

- `TILEOPS_MLA_FP8_SIMD` 由共享 `__init__` setdefault 为 `1` → import `mla_kv_cache_write_fp8_simd`，注册
  `ascend-mla-fp8-simd`（FP8 的商、clamp、E4M3FN 编码、NaN code 合成在一趟 64-lane SimdVF 内完成）；
- `TILEOPS_MLA_FP8_FASTDIV` 由共享 `__init__` setdefault 为 `1` → import `mla_kv_cache_write_fp8_fastdiv`，注册
  `ascend-mla-fp8-fastdiv`（`vdiv(precision="ftz_true")` + 每 64 lane 的 E4M3FN 边界风险掩码；整 step 只要有一个
  风险 lane 就在同一 SimdVF 内重跑 0-ULP exact 版；源码文档声明结果与 exact 版逐字节一致）；
- `TILEOPS_MLA_FP8_ROPE2D` 默认 `0`，本轮未开启（源码自带的 2026-12-21 记录：rope2d 模式 3 比现有 gather 更慢，
  故保持默认关闭；本次未重测）；
- base kernel 的默认：`TILEOPS_W4_MLA_STORE=both`、`TILEOPS_W4_MLA_SPLIT=balanced`、`TILEOPS_W4_MLA_VERS=1`、
  `TILEOPS_W4_MLA_STORE_L2=8`（`WBH_FV`，写留 L2 回写）、`TILEOPS_W4_MLA_LOAD_L2=4`（流式读不分配）、
  `TILEOPS_VECA_MLA_ROWS=0`（16-bit 64 行 / FP8 32 行）、`TILEOPS_VECA_MLA_ROPE_RUN=0`、
  `TILEOPS_VECA_MLA_BLOCKS` 未设置（现场查询 vector core 数，本机 56）。

单应用 candidate（例如把 5 个文件按相对路径拷进一个干净的 `TileOPs-ascend950/src/tileops/`，且共享
`kernels/ascend/__init__.py` 没有这两层门）时，先设 env、再显式 import 即可复现；本机 venv **没有安装 tileops dist**，
没有 entry-point 元数据，所以测量驱动用 `--module` 显式 import（正式安装环境由 `pyproject.toml` 的
`tileops.backends` entry point 完成同样的包初始化）：

```bash
export TILEOPS_MLA_FP8_SIMD=1
export TILEOPS_MLA_FP8_FASTDIV=1
python - <<'PY'
import tileops.kernels.ascend
import tileops.kernels.ascend.attention.mla_kv_cache_write  # base，必须在两个 FP8 变体之前注册
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_simd
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_fastdiv
from tileops.backend.registry import REGISTERED_KERNEL_TYPES as R
print(sorted(R["MLAKVCacheWriteFwdOp"]))
# ['ascend', 'ascend-mla-fp8-fastdiv', 'ascend-mla-fp8-simd']
PY
```

回退：`TILEOPS_MLA_FP8_FASTDIV=0` 回到 SimdVF exact 除法（`ascend-mla-fp8-simd`）；再把
`TILEOPS_MLA_FP8_SIMD=0` 则两个 FP8 变体都拒绝，回到 base 的 SimtVF FP8 路径。`TILEOPS_MLA_FP8_ROPE2D=1`
需要 SIMD/FASTDIV 同时开，会额外注册 `ascend-mla-fp8-rope2d`（本轮未测，不建议作为默认）。

## 依赖

- Python 3.12.9（源码编译的 venv）、torch `2.13.0+cpu`、torch_npu `2.13.0.rc1`、tilelang `0.1.15`；
- CANN 编译器/运行时 9.2.0，驱动 `26.2.rc1`，`ASCEND_NPU_ARCH=dav-3510`，Ascend950PR（56 vector cores）；
- 官方 runner 的导入链需要 `einops 0.8.2`（`benchmarks._cases` 无条件 import `workloads.attention.mla`）；
  算子本身不使用；
- 无新增第三方依赖；候选源码只 import `torch`、`tilelang`、`tileops` 与标准库。

## 如何加载 / 验证实际加载的是候选

在 `TileOPs-ascend950` 工作副本根目录：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_RT_VISIBLE_DEVICES=5        # 本提交只用卡 5；本机只允许 4/5/6
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
export PYTHONPATH="$PWD/src:$PWD"
python - <<'PY'
import hashlib
import tileops.kernels.ascend.attention.mla_kv_cache_write as base
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_simd as simd
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_fastdiv as fast
for m in (base, simd, fast):
    print(m.__file__, hashlib.sha256(open(m.__file__, "rb").read()).hexdigest())
PY
```

三个 sha256 应分别等于上表最后三行；两个 wrapper 的 sha 等于上表前两行。依赖的共享文件
`kernels/ascend/__init__.py` 应等于 `7512e4a8…9885`（由公共 PR 更新）。

## 运行测量与复核（本地配方）

本轮使用的驱动与打包脚本在开发机本地（未提交）：

- `/home/l00970450/work/submit/tools-mlakv/measure_operator.py`（从 `tools/` 复制后，仅对
  `MLAKVCacheWriteFwdOp` 加了下述三条 FP8 位视图 workaround）
- `/home/l00970450/work/submit/tools-mlakv/assemble_submission.py`
- 原始运行目录：`/home/l00970450/work/submit/runs/mlakv-20261227-1519-card5-r1/`、
  `...-1521-card5-r2/`、`...-1523-card5-r3/`（全部保留）；另有两个单例 FP8 验证目录
  `mlakv-probe-odd-fp8-card5` 与 `mlakv-probe2-odd-fp8-card5`
- 配方文档：`/home/l00970450/work/perf/submit-recipe.md`（本算子的小节已追加）

测量命令（在 `TileOPs-ascend950` 根目录、上述环境、`ASCEND_RT_VISIBLE_DEVICES=5`）：

```bash
python /home/l00970450/work/submit/tools-mlakv/measure_operator.py \
  --op MLAKVCacheWriteFwdOp --owner fanfangfei \
  --artifact-sha256 3857fe74aba7b7feca8701b45ca971f181c84b2c6f56d75c43d63e9699b7734d \
  --candidate-dir /home/l00970450/work/submit/repo/operators/MLAKVCacheWriteFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.ops.attention.mla_cache_write \
  --module tileops.kernels.attention.mla_cache_write \
  --module tileops.kernels.ascend.attention.mla_kv_cache_write \
  --module tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_simd \
  --module tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_fastdiv \
  --note "<FP8 reference workaround 说明，见下>" \
  --run-dir /home/l00970450/work/submit/runs/mlakv-<new>
```

`--module tileops.kernels.ascend` 只用于把共享 `__init__.py` 的 sha 记进
`environment.json.implementation_modules`，它不在 candidate/ 里；该 import 会执行包初始化，使默认门生效。
驱动会校验 candidate/ 每个非 `.md` 文件的 sha 都等于某个被 `--module` 导入模块的 sha（多文件指纹）。

打包与自检（在本提交仓库根目录；工作副本是 sparse checkout，`assemble_submission.py` 需要
`operators/MLAKVCacheWriteFwdOp/MANIFEST.yaml` 存在，临时用 `git show origin/team:...` 取出，打包后删除，
最终工作树只新增 `submission/`）：

```bash
python /home/l00970450/work/submit/tools-mlakv/assemble_submission.py \
  --operator MLAKVCacheWriteFwdOp --run-dir /home/l00970450/work/submit/runs/mlakv-<selected> \
  --artifact-sha256 3857fe74aba7b7feca8701b45ca971f181c84b2c6f56d75c43d63e9699b7734d --replace
python -B scripts/stages/check.py MLAKVCacheWriteFwdOp --seal
python -B scripts/stages/check.py MLAKVCacheWriteFwdOp
python -B scripts/stages/check.py MLAKVCacheWriteFwdOp --preview
```

### 本机 torch_npu 的 FP8 限制与参考 workaround（只改本地驱动，未改开发树）

官方 verify 在本机对两个 FP8 case（`ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32`、
`odd-tokens-neox-fp8-float16-float8_e4m3fn-float16`）会因 torch_npu 对 `float8_e4m3fn` 的算子缺失而报错，
驱动里加了三处**数值等价**的位视图桩：

1. `workloads/attention/mla_cache_write.py::ref_program` 的 scatter
   `kv_cache.view(-1, D)[slot_mapping[written]] = stored.to(kv_cache.dtype)` 走 aclnnIndexPutImpl，
   报 `Tensor self not implemented for DT_FLOAT8_E4M3FN`。改为对同一 fp8 tensor 的 `uint8` 位视图做同一
   索引赋值（`stored.to(cache.dtype).view(torch.uint8)`），clamp/饱和/E4M3FN 转换与原参考完全相同；
2. 同一 workload 的 `verification`（旋转区间 Custom 校验）里 `flat_got[rows, latent:]` 是 fp8 高级索引，
   走 aclnnIndex 同样报错。改为先用 uint8 位视图取出同一批行，再 `view(float8_e4m3fn).double()`；
   `low/high/in_dtype` 与判定逻辑逐行保留（容差策略不变）；
3. `workloads/numerics.py::_unchanged` 的输入保持检查用 `torch.testing.assert_close`（aclnnIsClose）
   比较 fp8 cache 也报错；对 fp8 改用 `torch.equal(t.view(uint8), s.view(uint8))` 的逐 bit 相等比较。
   这对应共享 numerics 里已有的 NPU complex 分支思路。

三条桩都只改索引/比较的包装，不改数值与容差；6/6 case 的 `max_abs_err` 均为 `0.0`。**开发树与共享文件
均未修改**。新仓已提交公共修复 PR #51（是否合并以新仓状态为准）；在该修复落地前，正式 runner 在同一个
venv 上跑这两个 FP8 case 仍会报同样的三处错。

## 用例范围

官方 6 例全覆盖（`scripts/stages/cases.json`），每例 1 个输出 `kv_cache`，`checked_outputs = total_outputs = 1`：

| case | tokens | DC/PE | cache | fuse_rope / layout | 路由 | max_abs_err |
|---|---:|---|---|---|---|---:|
| `ds-v3-decode-bfloat16-bfloat16` | 64 | 512/64 | bfloat16 | no | `ascend` | 0.0 |
| `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32` | 4096 | 512/64 | float8_e4m3fn | yes / interleaved（cos/sin fp32） | `ascend-mla-fp8-fastdiv` | 0.0 |
| `ds-v3-prefill-bfloat16-bfloat16` | 16384 | 512/64 | bfloat16 | no | `ascend` | 0.0 |
| `ds-v3-prefill-float16-float16` | 16384 | 512/64 | float16 | no | `ascend` | 0.0 |
| `kimi-k2-rope-bfloat16-bfloat16-bfloat16` | 128 | 512/64 | bfloat16 | yes / interleaved（cos/sin bf16） | `ascend` | 0.0 |
| `odd-tokens-neox-fp8-float16-float8_e4m3fn-float16` | 7 | 512/64 | float8_e4m3fn | yes / neox（cos/sin fp16） | `ascend-mla-fp8-fastdiv` | 0.0 |

覆盖 bf16/fp16/fp8 cache、fuse_rope 与非 fuse_rope、neox/interleaved、cos/sin fp32/bf16/fp16、FP8 有 scale。
补充正确性：本机 venv 先 `import tileops.ascend` 再
`pytest tests/ops/test_mla_kv_cache_write_ascend.py -q --tileops-device npu`，**9 passed in 72.18s**
（log `work/submit/logs/mlakv-pytest-card5.log`）。
未覆盖（官方 6 例之外）：`latent_dim`/`rope_dim` 不是 64 倍数的 FP8 调用（会落到 base 的逐元素/SimtVF 路径）、
非 32B 对齐行宽的 scatter 逐元素回退、`TILEOPS_MLA_FP8_ROPE2D=1` 的 rope2d 变体、`slot_mapping=-1` 的跳过路径
（测试文件覆盖，本协议 6 例无 -1）。

## 计时口径

- 官方 `benchmarks.ascend.timing.ProfilerTimer`：预热 3 次、采样 15 次、每次 1 GiB flush（官方 flush kernel），
  `mean_device_busy_union_ms`（ffts 设备忙碌区间并集的算术平均），`mbu_peak=1600000000000`、
  `mfu_peak=378470400000000`；正确性走官方 `benchmarks.ascend.runner.benchmark_case` →
  `workloads.numerics.verify`；
- 本轮 protocol 为 `development-only-unlocked`：站点 `require_reservation` 只绑定设备 0 且要求主机只有
  `/dev/davinci0`，与本任务只用卡 5 冲突；本机也没有 `--clock-config` 锁频工具，因此没有写
  `ascend950-profiler-locked-v1`；
- 共 3 个完整轮（卡 5，不同时间窗）全部保留，未删样本；每轮 6 例 × 15 样本。按「单样本 > 1.5× 本 case
  中位数」计数：r1=0、r2=0、r3=7（其中 5 个 >2×）；按污染最少、再取均值更高选 r2 作为提交轮（均值
  **58.0355%**，目标 90%，故本包为 **S3 optimization**，不是 S4 candidate），r1/r3 的原样数据保存在
  `work/submit/runs/`；逐例结果见 `experience.md` 的「实测结果」；
- 正确性输入种子由 `sha256("MLAKVCacheWriteFwdOp::<case_id>")` 前 4 字节小端生成，与
  `check.py --describe` 的 `seed` 一致（6 例全 measured，`seed` 逐例核对）。

## 已知限制

- **为什么是 S3 而不是 S4**：新仓旧 `MANIFEST.yaml` 的 `direct` 来自旧的 4 例/代表 case 口径（登记 MBU
  112.83%）；当前 `cases.json` 是 6 例（含 2 个 FP8 小例）且要求 6 例等权算术平均 ≥ 90%。本轮官方协议实测
  6 例均值 **58.04%**。三个小例的 90% 目标延迟分别是 0.103 µs（decode）、0.218 µs（kimi-k2-rope）、
  0.0088 µs（odd-tokens），已经低于本机空 kernel 的发射地板（历史实测 grid=1 约 0.57 µs、grid=56 约 1.54 µs），
  物理上不可能达 90%；即使两个 prefill 都跑到读带宽上界（按 declared_bytes 中约 19.0 MB 必读数据估算约
  199% MBU），仍需 fp8-rope 达到约 132% 才能让 6 例均值到 90%，而它实测只有约 25%。因此本算子在当前
  case 构成下不具备 S4 条件，按协议交 S3，并与 Paged/SSD/GLA/Mamba2 的 S3 包并列。
- **小工作集 launch 地板**：decode 64 token（148 KB）2.42 µs / 3.82%；kimi-k2-rope 128 token（313 KB）
  3.65 µs / 5.37%；odd-tokens 7 token（12.7 KB）2.67 µs / 0.30%。这些 case 的声明字节太小，发射与固定
  开销占主导，不是 kernel 访存效率问题。
- **FP8-rope 的剩余成本**：4096 token 的 cos/sin 每 token 一次 256 B DMA，加上 FP8 商/clamp/encode；
  本轮 18.56 µs / 24.94%。开发树里的 rope2d 尝试在旧口径下比现有 gather 更慢（源码 docstring 记录），
  默认仍关闭、未进 candidate。
- **L2 写吸收**：两个 prefill 的 37.88 MB 工作集写被 150 MB L2 吸收，官方 1 GiB flush 后仍可分配进 L2，
  MBU 达 156.8%/157.0%（>100% 是记账口径允许的，不代表 HBM 物理占用率）。
- **FP8 verify 的本地桩**：两个 FP8 case 的通过依赖本地驱动的三条位视图 workaround（见上），不是共享 tree
  的官方修复；不放松容差且 6/6 `max_abs_err=0.0`，但正式评审若在同一 venv 跑官方 runner 会复现三处报错，
  需等 PR #51 或等价共享修复。
- **候选范围**：共享 `kernels/ascend/__init__.py` 的 FP8 两层门不随 candidate；单应用 candidate 时须按
  「复现默认链」手工 export `TILEOPS_MLA_FP8_SIMD=1`、`TILEOPS_MLA_FP8_FASTDIV=1` 并 import 三个 Ascend
  模块；否则两个 FP8 case 落到 base 的 SimtVF 路径（旧口径约 46.66% 均值，本轮未重测）。
- **噪声与协议**：共享主机、无锁频、无独占，三轮均值 57.88–58.04% 的差异在 ±0.2 pp 内；换成锁频/独占
  窗口后建议用同一驱动复测再评审。
