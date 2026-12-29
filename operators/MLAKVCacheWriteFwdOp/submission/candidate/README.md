# MLAKVCacheWriteFwdOp 候选实现说明

## 来源与范围

本候选是开发树 `TileOPs-ascend950` **工作树**（HEAD `2362d1e9d7f48407867bd2463b0bbfee3ab2c023`）中本算子
**默认加载链**的七个模块，目录结构与 `src/tileops/` 一致。五个 Ascend 文件相对 HEAD 是**未提交新增**
（`git status` 为 `??`）：

- `mla_kv_cache_write.py`（16-bit/FP8 base；文件末尾有本算子专属、默认开的 `TILEOPS_MLA_FP8_MLAEXACT` 与 `TILEOPS_MLA_FP8_MLAEXACT_R3` 两个 import 门）；
- `mla_kv_cache_write_fp8_simd.py`（FP8 元素级 SimdVF，旧的 exact 除法镜像）；
- `mla_kv_cache_write_fp8_fastdiv.py`（硬件快除 + step 级 exact 回退，现为回退镜像）；
- `mla_kv_cache_write_fp8_mlaexact.py`（第 2 轮新增：Markstein fma 校正的 0-ULP 除法）；
- **`mla_kv_cache_write_fp8_mlaexact_r3.py`（第 3 轮新增、第 4 轮采用：Markstein 镜像 + staged payload 双缓冲，只对本镜像生效的 VERS=2）**。

`ops/attention/mla_cache_write.py` 与 `kernels/attention/mla_cache_write.py` 是 HEAD 已有的公共 wrapper
（本轮未改）。工作树里还有未被默认链 import 的 `..._fp8_rope2d.py`（共享门默认 0），**不在 candidate 内**。

| 候选文件 | 源文件（`src/tileops/`） | sha256 |
|---|---|---|
| `candidate/ops/attention/mla_cache_write.py` | `ops/attention/mla_cache_write.py` | `c7fe711f3cba70b44ab8b9d51775976b61939c65d42c7ee220cce8eba11f4f03` |
| `candidate/kernels/attention/mla_cache_write.py` | `kernels/attention/mla_cache_write.py` | `b1aeeeb84b173d5b791aac8f20d4dba419595dbf36c53c667c2d5625ed000564` |
| `candidate/kernels/ascend/attention/mla_kv_cache_write.py` | `kernels/ascend/attention/mla_kv_cache_write.py` | `bdcff9f2072826b9db0d2368ceb14e88a11b6aced5428bfde57896f4407d8a85` |
| `candidate/kernels/ascend/attention/mla_kv_cache_write_fp8_simd.py` | `kernels/ascend/attention/mla_kv_cache_write_fp8_simd.py` | `701c2e8eaf1746a2b7622cb973af48b0fe6bd0a1d3a4a354c8c24df31d2a3d8d` |
| `candidate/kernels/ascend/attention/mla_kv_cache_write_fp8_fastdiv.py` | `kernels/ascend/attention/mla_kv_cache_write_fp8_fastdiv.py` | `09d85041ef402281158d3b2161704a9ed441ea4604bb45e9381f15ee39faaa82` |
| `candidate/kernels/ascend/attention/mla_kv_cache_write_fp8_mlaexact.py` | `kernels/ascend/attention/mla_kv_cache_write_fp8_mlaexact.py` | `a5c30baa04d716b28b8d87812afc7b8698c9349442c9faee08b092d345f66076` |
| `candidate/kernels/ascend/attention/mla_kv_cache_write_fp8_mlaexact_r3.py` | `kernels/ascend/attention/mla_kv_cache_write_fp8_mlaexact_r3.py` | `5b6cd10313519bd4ced404bb044381fdfb5ac5e787bce679f7b8b75914b122cc` |

多文件组合指纹（`scripts/stages/check.py` 的 `fingerprint()` 算法）为
`9ef5589acd120e357439ad2979c7c64b43afc2c2c05a68ed0515ebed761ce565`，与
`environment.json.artifact_sha256`、`submission.json.candidate_sha256` 相同。

**共享文件不在 candidate 内**：`src/tileops/kernels/ascend/__init__.py`（sha256
`7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`）一行未动；它只负责打开
`TILEOPS_MLA_FP8_SIMD=1` 与 `TILEOPS_MLA_FP8_FASTDIV=1` 并 import 那两个模块。本轮新增的
`TILEOPS_MLA_FP8_MLAEXACT` 与 `TILEOPS_MLA_FP8_MLAEXACT_R3` 两个门**都写在 candidate 的 op 专属文件**
`mla_kv_cache_write.py` 末尾：默认值均为 `"1"`，`TILEOPS_MLA_FP8_MLAEXACT=0` 时不 import 新模块（默认链回到
fastdiv），`TILEOPS_MLA_FP8_MLAEXACT_R3=0` 时退回第 2 轮 Markstein 镜像；r3 模块内 `_enabled()` 的
`TILEOPS_MLA_FP8_MLAEXACT_R3` 默认也为 `"1"`（import 门与模块门同开同关）。
该共享文件仍通过测量驱动的 `--module tileops.kernels.ascend` 记入
`environment.json.implementation_modules`（供复核），**未随 candidate 提交**。

## 第 2 轮改动：为什么 fastdiv 反而该被替换

`mla_kv_cache_write_fp8_fastdiv.py` 的设想是「硬件 `vdiv(ftz_true)` + 每 64 lane 的
`((bits(q)+1) & 0x7FFFC) == 0` 风险判定 + step 级 0-ULP 回退」。对当前官方数据它有两个致命事实：

1. bf16 只有 128 个尾数类，`x / 0.75` 的结果低 20 位只落在少数几个位型上；CPU 穷举官方分布得到
   **13.1% 的 lane** 命中风险条件（6.7% low20=0 + 6.4% low20=0x80000），**128/128 个 32-row step 都含风险 lane**；
2. 因此每个 step 的 fast 和 exact 两趟**都执行**。按生成码数，per 64-lane chunk 约 44 条向量指令
   （fast 14 + exact 30），而不是 14 或 30。

用探针 kernel 分段消融（卡 4，官方同一 case，1 次 warmup + 3 次 1 GiB flush）得到（µs）：

| 变体 | 耗时 | 说明 |
|---|---:|---|
| 完整 fastdiv 镜像 | 18.40 | 当前默认 |
| 去掉 quant（保留搬运/rope/store） | 6.77 | quant 共 ≈11.6 µs（63%） |
| 去掉 exact 回退（只留 fast 趟） | 10.77 | exact 回退单独 ≈7.6 µs |
| 去掉 rope（gather + SimtVF） | 16.00 | rope ≈2.4 µs |
| 去掉 store | 16.23 | store ≈2.2 µs |
| 只留 load（去 rope+quant+store） | 6.19 | 发射+三步 load 地板 |

`TILEOPS_MLA_FP8_FASTDIV=0`（纯 SimdVF exact 镜像）实测 18.47 µs，与 FASTDIV=1 的 18.56 µs 几乎相同，
也印证了 fastdiv 目前没有收益、只是在 exact 之外白跑一趟 fast。

### Markstein fma 校正（第 2 轮新增，仍为 r3 镜像的基础）

`mla_kv_cache_write_fp8_mlaexact.py` 每个 block 只算一次正确舍入的倒数
`r = vdiv_0ulp(1.0, scale)`（0-ULP 模板，一次 21 条指令，可忽略），之后每个 64-lane chunk：

```
q0  = RN(x * r)
rem = fma(q0, -s, x)
q   = RN(q0 + rem * r)
```

Markstein 定理：`r = RN(1/s)`、`q0` 在 exact 商 1 ulp 内时，`q` 就是正确舍入的 `RN_f32(x/s)`；再走原
clamp(-448,448) → `vcvt(ROUND_R, sat=True)` → NaN code（`bits(x)>>24`）→ `vsts`。生成码 **17 条/ chunk**
（原 44 条）。两个细节：

- **-0.0**：`fma` 会把 `-0.0` 的符号丢掉（`q` 变 `+0.0`，FP8 code 从 0x80 变 0x00）。`value==0` 时选
  `q0`（`±0.0 * r` 保持原符号），2 条指令；
- **Inf/溢出**：`q0=inf` 时 `fma` 出 `inf - inf = NaN`。`q` 是 NaN 时选回 `q0`（Inf 经 clamp 得 ±448），
  2 条指令。NaN 输入走原有 `vcmp_ne(value,value)` 的 NaN code 路径，`q` 的 NaN 不影响结果。

验证（都在卡 4）：

1. **CPU 穷举**：对全部 65536 个 bf16 位型与全部 65536 个 fp16 位型 × scale
   {0.75, 1.0, 0.3, 1.3, 3.0, 0.03125, 7.0}，与 `torch` 的 `float32` 除法再 `clamp`+fp8 转换对比：
   **只有 -0.0 一个位型不同**，按上面的 `value==0` 选择修好后 0 mismatch（含 subnormal/±Inf/NaN/溢出）；
2. **kernel 逐字节**：两个官方 FP8 case 上新 kernel 与 `simd`（纯 exact）、旧 `fastdiv` 逐字节相同
   （`bytes=0`）；合成用例覆盖 `-0.0 / NaN / ±Inf / 448*scale / 500*scale / ±3e38 / 2^-133`、
   bf16/fp16、neox/interleaved、cos/sin fp32/fp16/bf16、no-rope、tokens=3/137/1000、
   scale∈{0.75,1.0,3.0,0.3,1.3,0.03125,32.0,-0.75}，全部与 exact 逐字节相同。
   （附带发现：旧 fastdiv 在 scale=1.3 时与 exact 相差 330 bytes，是旧镜像自身的漏判；新镜像与 exact 一致。）
3. **官方 verify**：官方 6 例、协议 3/15/1 GiB、两轮全 measured，每例 1/1 输出、`max_abs_err=0.0`（见
   `results.jsonl`）。

## 第 3 轮采用（第 4 轮重测）：只对 Markstein 镜像生效的 VERS=2

第 3 轮扫描了 8 个语义无损候选，唯一正收益是「把 base 已有的 `TILEOPS_W4_MLA_VERS=2`（staged payload
双缓冲）只加在 Markstein 镜像上」：同窗 A/B/A（fp8-rope，read-flush 5 reps）里 A1b 12.56–12.92 µs →
**B1 12.43 µs**（−2.6%，B1 五个样本 12.12–12.55 全部低于 A1b 最小值 12.56）。第 3 轮的官方轮 r1–r6 被整机
load 95–131 污染（所有 case 慢 30–60%，部分 source_changed），按规则未采用并回退；第 4 轮主机回落后
（2026-12-29 00:06–00:08，卡 4，1 分钟 load 31.6→29.7，卡 4/5/6 无其它进程，无其它 agent 测卡 4），
candidate `9ef5589a` 重跑官方两轮：

| 轮 | 6 例均值 MBU | passed | source_changed | >2×中位数样本 |
|---|---:|---:|---|---:|
| `work/fp8rope-1228/r4-official/r1`（采用） | **60.1867%** | 6/6 | false | 0 |
| `work/fp8rope-1228/r4-official/r2` | 60.1658% | 6/6 | false | 0 |

采用轮 r1 逐例：decode 2.447 µs/3.7797%、**fp8-rope 11.861 µs/39.0240%**、prefill bf16 15.062 µs/157.1849%、
prefill fp16 15.254 µs/155.2058%、kimi 3.500 µs/5.5961%、odd 2.414 µs/0.3294%。相对上一提交轮（59.7518%，
fp8-rope 12.192 µs/37.9629%）6 例均值 +0.435 pp；其中 fp8-rope −0.331 µs（−2.7%）单独贡献约 +0.18 pp，
其余 5 例 MBU 之和 +1.55（即均值 +0.26 pp）是未改路径的窗口波动，不能算作 r3 的收益。两轮相差 0.021 pp；
r1 的逐样本最大 max/median 为 1.35（r2 为 1.58），故采用 r1。**本轮采用 R3**。

## 注册表与默认门

默认注册表 5 个 key：`ascend`（base）、`ascend-mla-fp8-simd`（`preferred_over={"ascend"}`）、
`ascend-mla-fp8-fastdiv`（`preferred_over={"ascend","ascend-mla-fp8-simd"}`）、
`ascend-mla-fp8-mlaexact`（`preferred_over={"ascend","ascend-mla-fp8-simd","ascend-mla-fp8-fastdiv"}`）、
**`ascend-mla-fp8-mlaexact-r3`（`preferred_over` 再加 `ascend-mla-fp8-mlaexact`；后两个 key 只接 FP8 cache
且 `latent_dim % 64 == 0 and rope_dim % 64 == 0` 的调用）**。6 个官方 case 的路由：

- 4 个非 FP8 case（decode、两个 prefill、kimi-k2-rope）→ `ascend`（base；四个 FP8 镜像的 `refusal` 拒绝非 FP8）；
- 2 个 FP8 case（`ds-v3-fp8-rope-...`、`odd-tokens-neox-fp8-...`）→ **`ascend-mla-fp8-mlaexact-r3`**。

测量 shell **没有 export 任何 `TILEOPS_MLA_*` / `TILEOPS_W4_MLA_*` / `TILEOPS_VECA_MLA_*`**。默认值：

- `TILEOPS_MLA_FP8_SIMD=1`、`TILEOPS_MLA_FP8_FASTDIV=1`：共享 `kernels/ascend/__init__.py` 的 setdefault
  （import simd 与 fastdiv 两个回退镜像）；
- **`TILEOPS_MLA_FP8_MLAEXACT=1`、`TILEOPS_MLA_FP8_MLAEXACT_R3=1`**：来自 candidate 的 `mla_kv_cache_write.py` 末尾（依次 import 两个镜像）；
- `TILEOPS_MLA_FP8_ROPE2D=0`：rope2d 不 import；源码自带 2026-12-21 记录（mode 3 比现有 gather 更慢，
  mode 2 即使位置读免费也只能把旧口径 6 例均值抬到约 51.6%），本次未重测；
- base kernel 默认：`TILEOPS_W4_MLA_STORE=both`、`SPLIT=balanced`、`VERS=1`（r3 镜像固定 `VERS=2`）、`STORE_L2=8`（`WBH_FV`）、
  `LOAD_L2=4`（流式读不分配）、`TILEOPS_VECA_MLA_ROWS=0`（16-bit 64 行 / FP8 32 行）、`ROPE_RUN=0`、
  `BLOCKS` 未设置（现场查询 vector core 数，本机 56）。

单应用 candidate（把 7 个文件按相对路径拷进干净的 `src/tileops/`）时，不需要任何 env：共享 init 打开
SIMD/FASTDIV，candidate 的 base 打开 MLAEXACT 与 MLAEXACT_R3；显式 import 五个 Ascend 模块即可复现：

```bash
python - <<'PY'
import tileops.kernels.ascend
import tileops.kernels.ascend.attention.mla_kv_cache_write        # base + MLAEXACT/MLAEXACT_R3 门
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_simd
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_fastdiv
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_mlaexact
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_mlaexact_r3
from tileops.backend.registry import REGISTERED_KERNEL_TYPES as R
print(sorted(R["MLAKVCacheWriteFwdOp"]))
# ['ascend', 'ascend-mla-fp8-fastdiv', 'ascend-mla-fp8-mlaexact', 'ascend-mla-fp8-mlaexact-r3', 'ascend-mla-fp8-simd']
PY
```

回退：`TILEOPS_MLA_FP8_MLAEXACT_R3=0` → 第 2 轮 `ascend-mla-fp8-mlaexact`；`TILEOPS_MLA_FP8_MLAEXACT=0` → 旧 `ascend-mla-fp8-fastdiv`；`TILEOPS_MLA_FP8_FASTDIV=0` →
`ascend-mla-fp8-simd`（纯 exact）；再 `TILEOPS_MLA_FP8_SIMD=0` → base 的 SimtVF FP8 路径。
`TILEOPS_MLA_FP8_ROPE2D=1` 仍默认关、本轮未测。

## 依赖

- Python 3.12.9（源码编译的 venv）、torch `2.13.0+cpu`、torch_npu `2.13.0.rc1`、tilelang `0.1.15`；
- CANN 编译器/运行时 9.2.0，驱动 `26.2.rc1`，`ASCEND_NPU_ARCH=dav-3510`，Ascend950PR（56 vector cores）；
- 官方 runner 的导入链需要 `einops 0.8.2`；算子本身不使用；
- 无新增第三方依赖；候选源码只 import `torch`、`tilelang`、`tileops` 与标准库。

## 如何加载 / 验证实际加载的是候选

在 `TileOPs-ascend950` 工作副本根目录：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_RT_VISIBLE_DEVICES=4        # 本轮只用卡 4
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr-r3
export PYTHONPATH="$PWD/src:$PWD"
python - <<'PY'
import hashlib
import tileops.kernels.ascend.attention.mla_kv_cache_write as base
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_simd as simd
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_fastdiv as fast
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_mlaexact as exact
import tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_mlaexact_r3 as r3
for m in (base, simd, fast, exact, r3):
    print(m.__file__, hashlib.sha256(open(m.__file__, "rb").read()).hexdigest())
PY
```

五个 sha256 应分别等于上表最后五行；两个 wrapper 的 sha 等于上表前两行。共享
`kernels/ascend/__init__.py` 保持 `7512e4a8…9885`（本轮未动）。

## 运行测量与复核（本地配方）

本轮使用的驱动与打包脚本在开发机本地（未提交）：

- `/home/l00970450/advanced-compiler/team/fanfangfei/work/newrepo-submission/tools-mlakv/measure_operator.py`
  （三条 FP8 位视图 workaround，见下）；
- `.../tools-mlakv/assemble_submission.py`；
- 原始运行目录：`work/fp8rope-1228/r4-official/r1/`（第 4 轮采用）、`r2/`（干净对照），以及第 3 轮被负载
  污染的 `work/fp8rope-1228/official/r1..r6/`、第 2 轮 `work/fp8rope-1227/official2/{r1,r2,r3}/` 和上一提交轮
  `work/submit/runs/mlakv-20261227-1519-card5-r1/`、`-1521-card5-r2/`、`-1523-card5-r3/`（全部保留）；
- A/B/A（read-flush、5 reps、整算子 ffts）脚本：第 2 轮 `work/fp8rope-1227/ab_mlaexact.py`（数据
  `work/fp8rope-1227/ab3/{A1,B,A2}/summary.json`）、第 3 轮 `work/fp8rope-1228/ab_r3.py`（数据
  `work/fp8rope-1228/ab/{A,A1,A1b,B,B1,C,E,F,G,H,J}/summary.json`）；探针/校验：`check_mlaexact.py`、
  `check_final.py`、`probe_r3_nan.py`、`probe_timing.py`、`mlaexact_rope.asc`（生成码）；
- 配方文档：`/home/l00970450/work/perf/submit-recipe.md`（本算子小节有追加）。

测量命令（在 `TileOPs-ascend950` 根目录、上述环境、`ASCEND_RT_VISIBLE_DEVICES=4`）：

```bash
python .../tools-mlakv/measure_operator.py \
  --op MLAKVCacheWriteFwdOp --owner fanfangfei \
  --artifact-sha256 9ef5589acd120e357439ad2979c7c64b43afc2c2c05a68ed0515ebed761ce565 \
  --candidate-dir .../submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.ops.attention.mla_cache_write \
  --module tileops.kernels.attention.mla_cache_write \
  --module tileops.kernels.ascend.attention.mla_kv_cache_write \
  --module tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_simd \
  --module tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_fastdiv \
  --module tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_mlaexact \
  --module tileops.kernels.ascend.attention.mla_kv_cache_write_fp8_mlaexact_r3 \
  --run-dir .../runs/mlakv-<new>
```

`--module tileops.kernels.ascend` 只用于把共享 `__init__.py` 的 sha 记进
`environment.json.implementation_modules`；它不在 candidate/ 里。驱动会校验 candidate/ 每个非 `.md`
文件的 sha 都等于某个被 `--module` 导入模块的 sha（多文件指纹）。

打包与自检（在本提交仓库根目录；工作副本是 sparse checkout，`assemble_submission.py` 需要
`operators/MLAKVCacheWriteFwdOp/MANIFEST.yaml` 存在，临时用 `git show` 或拷贝提供，打包后删除，
最终工作树只新增 `submission/`）：

```bash
python .../tools-mlakv/assemble_submission.py \
  --operator MLAKVCacheWriteFwdOp --run-dir .../r4-official/r1 \
  --artifact-sha256 9ef5589acd120e357439ad2979c7c64b43afc2c2c05a68ed0515ebed761ce565 --replace
python -B scripts/stages/check.py MLAKVCacheWriteFwdOp --seal
python -B scripts/stages/check.py MLAKVCacheWriteFwdOp
python -B scripts/stages/check.py MLAKVCacheWriteFwdOp --preview
```

### 本机 torch_npu 的 FP8 限制与参考 workaround（只改本地驱动，未改开发树）

官方 verify 在本机对两个 FP8 case 会因 torch_npu 对 `float8_e4m3fn` 的算子缺失而报错，驱动里有三处
**数值等价**的位视图桩（与上一轮相同，未改）：

1. `ref_program` 的 scatter 走 aclnnIndexPutImpl 报 `Tensor self not implemented for DT_FLOAT8_E4M3FN`；
   改为同一 fp8 tensor 的 `uint8` 位视图赋值，clamp/饱和/E4M3FN 转换与原参考完全相同；
2. `verification`（旋转区间 Custom）的 `flat_got[rows, latent:]` 是 fp8 高级索引，走 aclnnIndex 同样报错；
   改为先用 uint8 位视图取出同一批行，再 `view(float8_e4m3fn).double()`；
3. `workloads.numerics._unchanged` 的 aclnnIsClose 比较 fp8 cache 也报错；对 fp8 改用
   `torch.equal(t.view(uint8), s.view(uint8))` 逐 bit 比较。

三条桩都只改索引/比较包装，不改数值与容差；6/6 case 的 `max_abs_err` 均为 `0.0`。**开发树与共享文件均未
修改**。新仓已提交公共修复 PR #51（是否合并以新仓状态为准）。

## 用例范围

官方 6 例全覆盖（`scripts/stages/cases.json`），每例 1 个输出 `kv_cache`，`checked_outputs = total_outputs = 1`：

| case | tokens | DC/PE | cache | fuse_rope / layout | 路由 | 提交轮 latency_ms / MBU |
|---|---:|---|---|---|---|---:|
| `ds-v3-decode-bfloat16-bfloat16` | 64 | 512/64 | bfloat16 | no | `ascend` | 见 `results.jsonl` |
| `ds-v3-fp8-rope-bfloat16-float8_e4m3fn-float32` | 4096 | 512/64 | float8_e4m3fn | yes / interleaved（cos/sin fp32） | `ascend-mla-fp8-mlaexact-r3` | 见 `results.jsonl` |
| `ds-v3-prefill-bfloat16-bfloat16` | 16384 | 512/64 | bfloat16 | no | `ascend` | 见 `results.jsonl` |
| `ds-v3-prefill-float16-float16` | 16384 | 512/64 | float16 | no | `ascend` | 见 `results.jsonl` |
| `kimi-k2-rope-bfloat16-bfloat16-bfloat16` | 128 | 512/64 | bfloat16 | yes / interleaved（cos/sin bf16） | `ascend` | 见 `results.jsonl` |
| `odd-tokens-neox-fp8-float16-float8_e4m3fn-float16` | 7 | 512/64 | float8_e4m3fn | yes / neox（cos/sin fp16） | `ascend-mla-fp8-mlaexact-r3` | 见 `results.jsonl` |

覆盖 bf16/fp16/fp8 cache、fuse_rope 与非 fuse_rope、neox/interleaved、cos/sin fp32/bf16/fp16、FP8 有 scale。
补充正确性：`pytest tests/ops/test_mla_kv_cache_write_ascend.py -q --tileops-device npu`（卡 4）：新默认
**9 passed in 72.33s**、`TILEOPS_MLA_FP8_MLAEXACT=0` **9 passed in 20.70s**（`work/fp8rope-1227/pytest-mlaexact.log`）；
旧镜像的卡 5 记录 `work/submit/logs/mlakv-pytest-card5.log` 仍保留。本轮新镜像另有 CPU 穷举 + kernel 逐字节对拍。
未覆盖（官方 6 例之外）：`latent_dim`/`rope_dim` 不是 64 倍数的 FP8 调用（落到 base）、非 32B 对齐行宽的
scatter 逐元素回退、`TILEOPS_MLA_FP8_ROPE2D=1` 的 rope2d 变体、`slot_mapping=-1` 的跳过路径（测试文件覆盖，
本协议 6 例无 -1；合成对拍里覆盖了 -1）。

## 计时口径与结果

- 官方 `benchmarks.ascend.timing.ProfilerTimer`：预热 3 次、采样 15 次、每次 1 GiB flush（官方 flush kernel），
  `mean_device_busy_union_ms`，`mbu_peak=1600000000000`、`mfu_peak=378470400000000`；正确性走官方
  `benchmarks.ascend.runner.benchmark_case` → `workloads.numerics.verify`；
- 第 4 轮 protocol 为 `development-only-unlocked`（站点 guard 只绑定设备 0、本机无锁频工具）；
- 第 4 轮（candidate 9ef5589a，卡 4）：`work/fp8rope-1228/r4-official/r1` **60.1867%（采用）**、`r2` 60.1658%；
  两轮均 `passed=6`、`source_changed=false`、0 个样本 >2×中位数。逐例与均值见 `results.jsonl`、
  `submission.json`（`results_sha256` 由 `--seal` 写入）；
- 第 2 轮（历史）两轮：`work/fp8rope-1227/official2/r1`、`r3`（卡 4，每轮 6 例 × 15 样本，全部保留，均值
  59.7518%）；
- 第 2 轮同窗 A/B/A（卡 4，整算子官方 benchmark 路径 ffts、5 reps、1 GiB **read-flush**、`ab_mlaexact.py`）：
  `ds-v3-fp8-rope`: A1 19.121 µs → **B 12.992 µs** → A2 19.420 µs（**1.49×**）；
  `odd-tokens`: 2.589/2.443 → 2.483 µs；`decode`: 2.971/2.893 → 2.907 µs；`kimi`: 4.168/4.180 → 4.218 µs
  （后三例不路由到新镜像，属噪声）。所有样本 max/median ≤1.61（<2×，无作废）。
  路由打印：A（`TILEOPS_MLA_FP8_MLAEXACT=0`）FP8 两例 → `ascend-mla-fp8-fastdiv`；
  B（默认）→ `ascend-mla-fp8-mlaexact`；其余 4 例两臂均 → `ascend`。
- 上一提交轮（旧镜像，3 轮）保留在 `work/submit/runs/mlakv-20261227-*`，选 r2 均值 58.0355%；第 2 轮 Markstein
  镜像把 `ds-v3-fp8-rope` 从 18.556 µs/24.94% 降到 12.192 µs/37.96%（6 例均值 59.7518%）；第 3/4 轮 r3 再降到
  11.861 µs/39.02%，6 例等权均值 **60.1867%**（见 `submission.json`）。

## 已知限制

- **S4 仍不成立**：三个小例的 90% 目标延迟（0.103 / 0.218 / 0.0088 µs）低于本机空 kernel 发射地板
  （grid=1 约 0.57 µs、grid=56 约 1.54 µs）；即使两个 prefill 都跑到读带宽上界（按 declared_bytes 估算约
  199% MBU），仍需 fp8-rope 达到约 132% 才能让 6 例均值到 90%。r3 把 fp8-rope 提到约 39%，6 例均值
  60.19%，按协议仍交 S3 optimization。
- **FP8-rope 剩余成本**：quant 约 4.5–5 µs、rope（4096 次 256 B cos/sin gather + SimtVF 旋转）约 2.4 µs、
  store 约 2.2 µs、发射+三步 load 地板约 6.2 µs。第 3 轮把 `TILEOPS_W4_MLA_VERS=2` 只加在 Markstein 镜像上
  （即 r3）：同窗 A/B/A fp8-rope 12.76–12.86 → 12.43 µs（−2.6%），第 4 轮官方 12.192 → 11.861 µs（−2.7%），
  已设为默认。已证负：codes+cos_sin 一起 version（+0.58 µs）、rows=16（12.96 µs）、rows=64（13.38 µs，加版本
  超 UB −33924 B）、quant 17→13 条（±NaN/负 scale ±0.0 契约不成立）、gather 批量化（12-21 rope2d 记录）。
  decode/kimi/odd 的发射地板约 2.3–2.5 µs，已无进一步信号；S4 需先改小例门槛/豁免。
- **fastdiv 回退镜像的已知缺陷**：scale=1.3 时其风险掩码会漏判（合成对拍 330 bytes 与 exact 不同）；
  本轮默认链使用 mlaexact，不再暴露该缺陷。两者对官方 6 例（scale=0.75）逐字节相同。
- **FP8 verify 的本地桩**：6/6 的通过依赖本地驱动的三条位视图 workaround；容差没有放松且 6/6
  `max_abs_err=0.0`，但正式评审若在同一 venv 跑官方 runner 会复现三处报错，需等 PR #51 或等价共享修复。
- **候选边界**：共享 `kernels/ascend/__init__.py` 的 `TILEOPS_MLA_FP8_SIMD/FASTDIV` 门不随 candidate；
  `TILEOPS_MLA_FP8_MLAEXACT` 与 `TILEOPS_MLA_FP8_MLAEXACT_R3` 两个门在 candidate 的 base 文件（及 r3 模块的
  `_enabled`）里，默认开；候选共 7 个文件，共享文件一行未动。
- **噪声与协议**：共享主机、无锁频、无独占；第 3 轮官方 r1–r6 被 load 95–131 污染（全部 case 慢 30–60%），
  第 4 轮在 1 分钟 load 31.6→29.7（卡 4/5/6 无进程；5/15 分钟均值 40.8/47.1 仍在回落）重跑，两轮均
  clean、逐样本 max/median ≤1.58；r1/r2 均值差 0.021 pp，建议锁频/独占后复核。
- **未覆盖路径**：官方 6 例没有 `slot_mapping=-1`、非 64 倍数 FP8、非 32B 对齐 scatter 回退、rope2d 变体；
  这些由测试/合成对拍/base refusal 覆盖，但不在本协议 6 例里。
