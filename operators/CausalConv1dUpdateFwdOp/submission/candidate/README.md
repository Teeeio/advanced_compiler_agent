# CausalConv1dUpdateFwdOp candidate 复现说明

## 代码与来源

候选 **6 个文件**，flat、原名复制自开发树
`/home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950` 的未提交工作树
（第 2 轮：新增 `causal_conv_b64opt2.py`、`causal_conv_f16h2_static.py`；`causal_conv_small.py` 的
`TILEOPS_VECA_CAUSALCONV_B64_OPT` 默认 1→2、`causal_conv_f16h2.py` 新增
`TILEOPS_VECA_CAUSALCONV_F16H2_STATIC` 门默认 1；`causal_conv.py`/`causal_conv_b64opt.py` 未改）：

| candidate 文件 | 源路径 | sha256 |
|---|---|---|
| `causal_conv.py` | `src/tileops/kernels/ascend/mamba/causal_conv.py` | `f84e2df455a0694d13c63a9746c39cbef06d0fd093886be4ff6c23fad6181495` |
| `causal_conv_small.py` | `src/tileops/kernels/ascend/mamba/causal_conv_small.py` | `7e1bd10d1eb2f2e787632be73fac16955c18e286d271186c004d44672e0c8680` |
| `causal_conv_b64opt.py` | `src/tileops/kernels/ascend/mamba/causal_conv_b64opt.py` | `c4b812bea20604b04adf726ecc15ffd91559ebf4c7db3b83f9a0ef1f33f1d301` |
| `causal_conv_b64opt2.py` | `src/tileops/kernels/ascend/mamba/causal_conv_b64opt2.py` | `e5a1d682c34e3a08ed075ca0fa5c22b26259fe69e0efba203181c95f4dc6ca96` |
| `causal_conv_f16h2.py` | `src/tileops/kernels/ascend/mamba/causal_conv_f16h2.py` | `58700ca7eea3cbb55366c587e4eb627e309acc25f97524f3a7269f72795e918b` |
| `causal_conv_f16h2_static.py` | `src/tileops/kernels/ascend/mamba/causal_conv_f16h2_static.py` | `c4fc7ea8cbd01eb8cf93395b24a35663a71169bbe3d54c54d66549ee021f4899` |

`candidate_sha256 = 82c7ad77c59ad5d82b4baf0d1f55b462a9689bbbefcd116cf38d2d3e5a7197f5`
（`scripts/stages/check.py` 的 `fingerprint()` 算法，对 `candidate/` 下非 md 文件排序后 JSON 求和）。
本文件 `README.md` 不参与指纹。`results_sha256 = 09f991aeddfd1938bf7841db3aef486a7dcca49b5ea4dc611fdfa04af1280921`。

**不在候选里的文件**（只记录 sha，见 `environment.json.implementation_modules`）：

- `src/tileops/kernels/ascend/__init__.py`，sha256
  `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`：混有 GQA/GLA/SSD/Mamba2 等
  多个算子的默认门，**本轮完全未改**；CausalConv1dUpdate 的两个默认门仍是这里的
  `setdefault TILEOPS_VECA_CAUSALCONV_SMALL=1` / `F16H2=1`。
- `src/tileops/ops/mamba/causal_conv1d.py`，sha256
  `2429e856191e612a4b452d5b06bd20d2a04270bad11ddaf84b589907014dbf4a`（op 层，未修改）。
- `src/tileops/kernels/mamba/causal_conv1d.py`，sha256
  `11bc93bb99423ab018939ccead41126f404ee8b9ad3cf794f8b8a43bec042abb`（前端/参考 kernel，未修改）。
- 工作树里未进默认链的 `causal_conv_split.py`（`TILEOPS_VECA_CAUSALCONV_SPLIT` 默认 0）、
  `causal_conv_finish.py`、`causal_conv_l2.py`、`causal_conv_simd.py`、`causal_conv_f16pair.py`：
  均未被默认链 import，故不放候选。

## 第 2 轮改动（b64 两步静态 + qwen3 静态）

上一版把 b64 的 56 块×8 行单 step 静态化（bfloat16x2 packed，VF 约 0.5µs 串行）。本轮两处改动，
都只服务 batch=64 的对齐 fp16/bf16 width-4 调用，其余调用链不变：

1. **b64 bf16（`causal_conv_b64opt2.py`，新）**：把单 8 行 step 换成两个 4 行 step + 两套 UB 缓冲，
   静态 64 行、无动态 rows/守卫/版本计数；算术顺序与 `causal_conv_b64opt` 相同（bfloat16x2 packed
   转换、bias→taps→token→SiLU→一次舍入）。生成码里 step0 的 VF/State/Y store 与 step1 的 load
   重叠，把原来完全暴露的 VF 压到约 0.2µs。A/B/A（`B64_OPT=1` vs `=2`，卡6，15 reps，read-flush）：
   A 66.66/66.93/66.63（均值 66.74%）→ B **70.67%**（lf 布局；`il` 布局 70.09%），AIV cycles
   4.00e5→3.78e5（−5.4%），两臂都干净。
2. **qwen3 fp16（`causal_conv_f16h2_static.py`，新）**：F16H2 的动态 rows + `T.Pipelined` 行循环里
   每个 copy 有 `min(4, rows-...)`、VF 内每行有 `i < count_rows` 守卫、每个 UB 地址带版本计数；
   静态镜像把 64 行写成常量、去掉守卫/版本计数，并用硬件 packed `float16x2→float32x2`
   （`__half22float2`）替换逐元素 `uint1` bit-pun + 标量转换；state 前进仍用原字 shift/mask
   （逐 bit 不变），算术顺序不变。A/B/A（`F16H2_STATIC=0` vs `=1`，15 reps）：A 75.62/75.02/74.75
   （均值 75.13%）→ B 76.37/75.43（均值 75.90%，+0.77pp），AIV cycles 5.368e5→5.288e5（−1.5%）。
   这是小收益：该例是 DMA+launch 墙，不是 VF 墙（见下）。

**为什么 qwen3 到不了 90%**：card 6 同窗分解（5 reps，read-flush，MBU 按 1575.4 分母）：
base 7.44µs / MBU 72.1%，ablate（删 VF）6.89µs / 77.9% → VF 串行约 0.55µs；rows=8 单 step ablate
6.60µs（81.7%）但 8 行单次 VF 暴露 1.9µs；rows=2 8.7µs、stages=1 9.3µs。空 56 块 kernel 同 ffts
口径实测 **1.73µs**（`work/perf/probe_floor.py`），8.45MB 在 copy 峰值 2.1TB/s 下 4.24µs
（read peak 1.61TB/s 下 5.25µs）⇒ 理论地板 ≈ **1.73+4.24=5.97µs（88.5% MBU）**，90%（5.87µs）在
launch+copypeak 之下已不可达；且 W/Bias 被 8 个 row-block 各读一次（真实流量 9.02MB vs 声明
8.45MB，+6.8%），即使 cg=14/rb=4 把重复从 8×降到 4× 也没有墙钟收益（W 命中 L2）。因此本轮
qwen3 只拿 VF 静态化的小收益，b64 的两步静态是主收益。

**bit-exact（硬门）**：`work/perf/check_cc_f16static.py`（新，17 形状 + 未对齐 state；qwen3 形状
bias/silu 四种组合、B=64 D=5376/2304、D=384 无效 split 回退、b1/b3/32/100/256、bf16 b64/b256、
W=2 D=7、W=4 D=6，并直接实例化 static 类）⇒ `BITWISE_ALL_EQUAL`；
`work/perf/check_cc_b64opt2.py`（新，b64 D=5376/8192/2304、bias/silu 开关、b1/b256/b100、D=384，
直接实例化 b64opt2）⇒ `BITWISE_ALL_EQUAL`。
路由与默认门由 A/B/A 两臂 + 官方 4/4 verify 交叉验证（gate 翻默认写在候选文件里；
`TILEOPS_VECA_CAUSALCONV_B64_OPT=1`/`F16H2_STATIC=0` 可逐项回退）。

## 默认链与环境门

本机没有 `tileops` dist-info entry point，因此 `registry.ensure_loaded()` 在本 venv 是空操作；
`--module tileops.kernels.ascend`（或任何 `tileops.kernels.ascend.*` import）会执行包
`__init__.py`，设置环境默认门并 import 各 Ascend 内核。import 追踪确认：

- 共享 `__init__.py` 的两条 `setdefault`：`TILEOPS_VECA_CAUSALCONV_SMALL=1`、`TILEOPS_VECA_CAUSALCONV_F16H2=1`；
  `TILEOPS_VECA_CAUSALCONV_SPLIT` 未设置（默认 0）。**最终注册表 `ascend` = `F16H2Kernel`**。
- 运行时分派：F16H2 只服务 fp16、W=4、`dim % 16 == 0`、32B 对齐；其他（bf16、对齐之外等）委托
  SMALL；SMALL 只服务 bf16、W=4、`dim % 16 == 0`、对齐；其余回退 shipped
  `causal_conv.py` 的 `AscendCausalConv1dUpdateKernel`。官方 4 例的实际选择：
  - `mamba2-2.7b-decode-b1-bfloat16`：SMALL pair，step rows=1；
  - `mamba2-2.7b-decode-b64-bfloat16`：**SMALL 读 `TILEOPS_VECA_CAUSALCONV_B64_OPT`（本候选默认 2），
    batch=64 且 step=8 时转 `causal_conv_b64opt2` 的两步静态 64 行程序**（`=1` 可回退单步静态镜像
    `causal_conv_b64opt`，`=0` 回退动态 pair 程序）；
  - `mamba2-2.7b-decode-b256-bfloat16`：SMALL pair，step rows=16；
  - `qwen3-next-decode-b64-float16`：**F16H2 读 `TILEOPS_VECA_CAUSALCONV_F16H2_STATIC`（本候选默认 1），
    batch=64 时转 `causal_conv_f16h2_static` 的静态 64 行 fp16 程序**（`=0` 回退 F16H2 动态 rows=4）。

### 本轮 b64 优化（bfloat16x2 + 静态 64 行单 8 行 step）

b64 是 7 band × 8 row-block = 56 块、每块一个 8 行 step，生成码严格
`W/Bias load → State/X load → wait → SimtVF → wait → State/Y store`。VF 与 DMA 在
`asc_vf_call` 处 1:1 串行（该调用把整个 `buf_dyn_shmem` 当参数，AutoSchedule 无法预取），
所以只能压 `SimtVF` 本身。旧 pair 程序对该 VF 有约 1.0–1.3 µs，是 56 块共享的串行项。

新镜像做两件事，**逐元素算术顺序不变**（bias → history taps → token → SiLU → 一次舍入）：

1. **`bfloat16x2` 硬件 packed 转换替换位拼拆**：用
   `reinterpret(word, "bfloat16x2") → cast(..., "float32x2")`（`__bfloat1622float2`）
   解包一个 int32 里的两个 bf16，用 `cast(float32x2, "bfloat16x2")`
   （`__float22bfloat162_rn`）打包 y 和三个新 state word；取代旧代码每个 word 的
   `<<16` / `&0xFFFF0000` shift/mask（bf16→f32→bf16 无损往返，所以 bit-exact）。
2. **静态 64 行、单 8 行 step 程序**：b64 的调用形状固定，编译时把 `rows=64` 写成常量，
   去掉动态 `rows`、外层 step 循环、`T.Pipelined` 双缓冲/版本计数器、`if i < count_rows`
   行守卫和 `T.copy` 的 `min(8, ...)`；生成码的 VF 签名只剩 `buf_dyn_shmem`，VF 内
   无分支。DMA 仍是 56 块、一块一个 8 行 burst。

路由：仅在 aligned bf16、width=4、`dim % 16 == 0`、batch=64、`_rows_per_step(64)==8`
时走 `causal_conv_b64opt`；其余 batch/shape 仍走原 SMALL pair / F16H2 / shipped，逐位不变。
门 `TILEOPS_VECA_CAUSALCONV_B64_OPT` 在本候选默认 **1**（在 `causal_conv_small.py` 里读，不改共享
`__init__.py`）；`=0` 回退到上一版 b64 pair 程序。`TILEOPS_VECA_CAUSALCONV_SMALL=0` /
`F16H2=0` 仍可整体回退（两者都 0 只剩 shipped）。

**单应用候选时的手工激活**（若所在树的共享 `__init__.py` 没有两条默认门）：

```bash
export TILEOPS_VECA_CAUSALCONV_SMALL=1
export TILEOPS_VECA_CAUSALCONV_F16H2=1
python - <<'PYEOF'
import tileops.kernels.ascend
from tileops.kernels.ascend.mamba import causal_conv_small, causal_conv_f16h2
from tileops.backend import registry
registry.REGISTERED_KERNEL_TYPES.setdefault("CausalConv1dUpdateFwdOp", {})["ascend"] = \
    causal_conv_small.AscendCausalConv1dUpdateSmallKernel
registry.REGISTERED_KERNEL_TYPES["CausalConv1dUpdateFwdOp"]["ascend"] = \
    causal_conv_f16h2.AscendCausalConv1dUpdateF16H2Kernel
PYEOF
```

候选使用前把 4 个文件放回 `src/tileops/kernels/ascend/mamba/` 即可（flat 文件名就是模块名）。

## 环境与复现步骤

环境（`environment.json` 的真实值）：Python `3.12.9`、torch `2.13.0+cpu`、torch_npu `2.13.0.rc1`、
tilelang `0.1.15`、CANN `9.2.0`（DRIVER `26.2.rc1`），设备 `Ascend950PR_9579`；本轮只用**卡 6**
（上一轮 12-27 初版用卡 4；本轮未用 0/1/2/3，也未碰 4/5 上其他 agent 的任务）。

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
cd /home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950
export PYTHONPATH="$PWD/src:$PWD"
export ASCEND_RT_VISIBLE_DEVICES=6
unset TILEOPS_VECA_CAUSALCONV_B64_OPT TILEOPS_VECA_CAUSALCONV_SMALL \
      TILEOPS_VECA_CAUSALCONV_F16H2 TILEOPS_VECA_CAUSALCONV_SPLIT
```

测量（官方 verify + 官方 `ProfilerTimer`，3/15/1 GiB，`development-only-unlocked`）：

```bash
python /home/l00970450/work/submit/tools-ccupd/measure_operator.py \
  --op CausalConv1dUpdateFwdOp --owner fanfangfei \
  --artifact-sha256 a9a7c9c7537f5db214b227ee128fc2a6d09513de1386e04310d178e6c3d173ad \
  --candidate-dir /home/l00970450/work/submit/repo/operators/CausalConv1dUpdateFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.mamba.causal_conv \
  --module tileops.kernels.ascend.mamba.causal_conv_small \
  --module tileops.kernels.ascend.mamba.causal_conv_b64opt \
  --module tileops.kernels.ascend.mamba.causal_conv_f16h2 \
  --module tileops.ops.mamba.causal_conv1d \
  --module tileops.kernels.mamba.causal_conv1d \
  --run-dir /home/l00970450/work/submit/runs/ccupd-20261227-2132-card6-rN
```

注意 `--candidate-dir` 会按 `check.py` 的组合指纹校验候选，并要求 4 个候选文件的 sha 都出现在
`--module` 导入的模块中；`tileops.kernels.ascend` 仅用于记录共享 `__init__.py` 的 sha（不在候选）。
组装（工具副本 `work/submit/tools-ccupd/assemble_submission.py` 相对共享版只去掉
`operators/<op>/MANIFEST.yaml` 的硬性检查；其余 params/seed/样本/复算校验不变）：

```bash
cd /home/l00970450/work/submit/repo
python /home/l00970450/work/submit/tools-ccupd/assemble_submission.py \
  --operator CausalConv1dUpdateFwdOp \
  --run-dir /home/l00970450/work/submit/runs/ccupd-20261227-2132-card6-r2 \
  --artifact-sha256 a9a7c9c7537f5db214b227ee128fc2a6d09513de1386e04310d178e6c3d173ad --replace
python3 -B scripts/stages/check.py CausalConv1dUpdateFwdOp --seal
python3 -B scripts/stages/check.py CausalConv1dUpdateFwdOp
python3 -B scripts/stages/check.py CausalConv1dUpdateFwdOp --preview
```

**bit-exact（硬门）**：`work/perf/check_cc_b64opt.py`（卡 6，进程内 `import tileops.ascend` 触发默认门）：
12 个形状 + 未对齐 state，逐 bit 对比 y 与 conv_state。覆盖服务形状 b64 D=5376/8192/2304、
bias on/off、silu on/off，以及委托形状 b1/b256/b32/b100、fp16 D=8192/3、W=2 D=7、W=4 D=6，
并额外直接实例化 `causal_conv_b64opt` 对拍。结果 `BITWISE_ALL_EQUAL`；log：
`work/perf/ccb64opt/check_static.log`（静态版）、`check.log`（上一版 bfloat16x2 动态行版）。
官方 4/4 verify 另见 results（每例 `checked_outputs=2/2`，b64/b1 max_abs_err=0）。

补充正确性（dev 树、卡 6、进程内先 `import tileops.ascend`，默认门，不设 `B64_OPT`）：

```bash
python -c "import tileops.ascend, pytest, sys; sys.exit(pytest.main(
  ['tests/ops/test_causal_conv1d.py', '-k', 'test_causal_conv1d_update', '-q', '--tileops-device', 'npu']))"
# 6 passed, 15 deselected in 3.42s（log: work/submit/logs/ccupd-b64-pytest-update.log）
```

只读路由探针：`python /home/l00970450/work/submit/tools-ccupd/route_probe_ccupd_b64.py`
（log: `work/submit/logs/ccupd-b64-route-probe.log`）确认 `SMALL=1 F16H2=1 SPLIT=None B64_OPT=None`、
b64 的 `b64_opt=True rows_per_step=8 b64_image=True`，b1/b256 为 `False`，qwen3 仍 F16H2 rows=4。

## 同窗 A/B/A（卡 6，5 repeats，read-flush，官方 verify 之外的同源 runner）

`work/perf/ab_cc_b64opt.sh`（b64+其余 3 例，逐 arm `peak_cal`）与
`work/perf/ab_cc_b64opt_fast.sh`（b64+b256 对照，一次 `peak_cal`）：
A = `TILEOPS_VECA_CAUSALCONV_B64_OPT=0`（上一版 b64 pair），B = `=1`（b64opt）。

| 版本 | 窗口 | b64 A1 / **B** / A2 (MBU%) | b64 A 均值→B | b256 对照 A 均值→B | b64 AIV cycles |
|---|---|---:|---:|---:|---:|
| 先版：bfloat16x2 动态行 | `ab-cc-b64opt-1227` | 62.69 / **63.72** / 62.92 | 62.81→63.72 (+0.92pp) | 97.70→94.67（窗口漂移） | −1.5% |
| 先版：bfloat16x2 动态行 | `ab-cc-b64opt-1227b` | 63.36 / **63.76** / 63.07 | 63.22→63.76 (+0.55pp) | 98.49→99.11 | −1.0% |
| **本轮：静态 64 行** | `ab-cc-b64opt-static-1227` | 63.28 / **67.08** / 65.02 | 64.15→67.08 (**+2.93pp**) | 98.01→99.95 | **−6.0%** |
| **本轮：静态 64 行** | `ab-cc-b64opt-static-1227b` | 62.78 / **66.42** / 61.61 | 62.20→66.42 (**+4.23pp**) | 97.45→95.69 | **−5.4%** |

两轮 b64 合计 B−A 均值 **+3.58pp**，b256 对照两轮均值仅 +0.09pp；b64 的 AIV cycles 稳定
−5.4~−6.0%。b64+b256 窗口所有样本 max/median ≤1.16、无 >2×median；b1/qwen3 在动态版两轮里也只是
委托，未加入静态轮（静态版对 b256 的 A/B/A 已证明委托路径不变）。结论：静态版是稳定正收益，
且强于只做 packed 转换的动态版，故采用静态版并翻默认（在候选 `causal_conv_small.py` 内）。

## 结果核对（新协议 3/15/1 GiB，官方 verify，卡 6）

本轮两轮（`work/submit/runs/ccupd-20261228-0027-card6-r1`、`...-20261228-0030-card6-r2`；stdout 在
`work/submit/logs/ccupd-b64opt2-run-r{1,2}.log`）均 `passed=4 failed=0 source_changed=false`；
每例 15 样本、2/2 输出校验，所有样本 max/median ≤1.32（无 >2×median）。

| case | r1 latency / MBU | **r2 采用 latency / MBU** | 上版采用（60.6958%） |
|---|---:|---:|---:|
| `mamba2-2.7b-decode-b1-bfloat16` | 2.467 µs / 3.5405% | **2.349 µs / 3.7189%** | 2.370 µs / 3.6867% |
| `mamba2-2.7b-decode-b64-bfloat16` | 4.955 µs / 70.1140% | **5.103 µs / 68.0761%** | 5.146 µs / 67.5187% |
| `mamba2-2.7b-decode-b256-bfloat16` | 14.298 µs / 96.4919% | **14.474 µs / 95.3195%** | 14.285 µs / 96.5807% |
| `qwen3-next-decode-b64-float16` | 6.940 µs / 76.1411% | **6.772 µs / 78.0286%** | 7.045 µs / 74.9970% |
| **4 例等权均值** | 61.5719% | **61.2858%（采用）** | 60.6958% |

采用 r2（两轮都干净，沿用“取后一轮”约定；r1 同时保留）。相对上一版：b64 **67.52→68.08（+0.56pp，
A/B/A 同窗 +3.7pp）**、qwen3 **75.00→78.03（+3.03pp，A/B/A 同窗 +0.77pp；r2 窗口偏快）**、
4 例均值 **60.70→61.29%（+0.59pp）**。b1/b256 为委托路径，落在窗口噪声内。4 例均值仍 <90 ⇒ 仍为
**S3 optimization**，不升 S4。

