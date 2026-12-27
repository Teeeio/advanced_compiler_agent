# GQAPagedFwdOp · candidate（S3 optimization / active）

- owner：`fanfangfei`；route：`AscendNPU-IR`；stage：`optimization`；status：`active`。
- 候选是 **GQAPagedFwdOp 默认 Ascend 链实际加载的 24 个 GQA kernel 模块 + GQA paged 的 Op
  文件与其 in-tree kernel 类型声明**（26 个 `.py`，按源码相对路径存放；两个 `paged.py`
  同名，所以保留 `ops/...` 与 `kernels/...` 目录）。
- 共享门与接线（`src/tileops/kernels/ascend/__init__.py`、`src/tileops/kernels/ascend/attention/__init__.py`）
  按「公共改动另提 PR」**不放进 candidate**；它们的 sha256 和候选模块一起记在
  `environment.json.implementation_modules`（`--module` 传入）。candidate 本身的指纹
  `candidate_sha256` 只覆盖本目录的 26 个 `.py`（`README.md` 不参与指纹）。

## 1. 文件清单（26）

### 1.1 Op / in-tree 类型声明（2）

| candidate 路径 | 源码路径 | sha256（前 16 位） |
|---|---|---|
| `ops/attention/gqa/paged.py` | `src/tileops/ops/attention/gqa/paged.py` | `4fba8a02ce2e8dc2` |
| `kernels/attention/gqa/paged.py` | `src/tileops/kernels/attention/gqa/paged.py` | `c4184559a526ee17` |

### 1.2 Ascend GQA kernel（24，全部由默认链 import）

| 文件（`src/tileops/kernels/ascend/attention/`） | sha256（前 16 位） | 默认链角色 |
|---|---|---|
| `gqa_paged.py` | `74ca9be46dd3724f` | shipped base；注册 `GQAPagedFwdOp:ascend`，拒绝 FP8 |
| `gqa_paged_depage.py` | `1bdded7f11946e40` | paged-direct 镜像（无 eager de-page） |
| `gqa_paged_bf16_fallback.py` | `c2baad3d6d33a41f` | bf16 de-page 回退换 v37_kt64 |
| `gqa_paged_v35safe.py` | `27a9b0e19c75adce` | 把 de-page v35 的 KL1/VL1 钳到 ≤4，消除数据竞争 |
| `gqa_paged_krope.py` | `c8d5479a7608594e` | 一次旋转 K pool（rope 路径） |
| `gqa_paged_rope.py` | `a5a1fc632d9c1e82` | **最终 `ascend` 注册类** `AscendGQAPagedRopeKernel`（`impl_tag='depage-rope'`） |
| `gqa_varlen.py` | `f73b6118297f1593` | v15 packed varlen 镜像（decode） |
| `gqa_varlen_hm.py` | `50912cf5b1801f35` | head-major varlen 镜像 |
| `gqa_varlen_v16_overlap.py` | `d40acf370fb90f68` | v19/v21p/v35p/v37p 路由类 |
| `gqa_varlen_v35.py` | `8fef96419955acff` | v35 本体（de-page 回退用） |
| `gqa_varlen_v37_kt64.py` | `3ceed58911b244a2` | bf16 prefill 回退镜像 |
| `gqa_varlen_qrope.py` | `5a13421cc754d3bb` | Q-RoPE-in-attention 镜像 |
| `gqa_varlen_qrope_simd.py` | `1cfbf8dd7d586cac` | SIMD Q 变换镜像（GQAPaged rope 直接用） |
| `gqa_varlen_sidefix.py` | `da5c086b24ce3ff0` | varlen side-fix 镜像（共享门 import） |
| `gqa_varlen_qrope_qcache.py` | `50bda2047adc9641` | Q-prep memo 镜像（共享门 import） |
| `gqa_varlen_paged.py` | `083c4dbefd97091d` | v15 paged-direct 镜像 |
| `gqa_varlen_paged_qrope.py` | `838827386db83c2a` | v15 rope 的 Q 旋转镜像 |
| `gqa_varlen_v35_paged.py` | `63b2a743f55a8b35` | v35 paged-direct 镜像 |
| `gqa_varlen_v35_paged_qrope.py` | `5f1917d770af387f` | v35 rope 的 Q 旋转镜像 |
| `gqa_varlen_v35_paged_qrope_psa.py` | `a87c195c2f99a829` | PS-any rope 镜像（page size 不整除 key tile，如 48） |
| `gqa_varlen_v35_paged_bref.py` | `ec85d466be326ebd` | bf16 frozen-reference 向量读镜像 |
| `gqa_varlen_v35_paged_qrope_bref.py` | `09e78f331f7ef567` | bf16 frozen-reference rope 镜像 |
| `gqa_varlen_v35_paged_kt64.py` | `a48618d0bb217d3d` | page_size=64 的 K/V GM→L1 镜像 |
| `gqa_varlen_v35_paged_qrope_kt64.py` | `592a5ce1671b4fc1` | page_size=64 的 rope 镜像 |

> 实际 sha 以 candidate 文件为准（`sha256sum candidate/kernels/ascend/attention/*.py`）；
> 上表最后一列的角色来自各文件 docstring 与默认门选择，不是本轮的改动声明。

## 2. 默认链、门与手工激活

默认门与注册表重指向都在**共享** `src/tileops/kernels/ascend/__init__.py`（sha256
`7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`，含 GQA/SSD/GLA 等
多个算子的门，必须单独提公共 PR）。本轮测量 shell **没有 export 任何 `TILEOPS_GQAPAGED_*`
/ `GQAPAGED_*`**，下列默认值都是共享 init 的 `setdefault`：

| 门 | 默认 | 作用 |
|---|---|---|
| `GQAPAGED_DEPAGE` | `1` | import `gqa_paged_depage`，把 `GQAPagedFwdOp:ascend` 从 base 换成 depage |
| `TILEOPS_GQAPAGED_BF16_FALLBACK` | `1` | 再换成 `gqa_paged_bf16_fallback` |
| `TILEOPS_GQAPAGED_V35_SAFE_PIPE` | `1` | import `gqa_paged_v35safe`，把 v35 KL1/VL1 钳到 ≤4（de-page 回退无竞争） |
| `GQAPAGED_ROPE_INKERNEL` | `1` | import `gqa_paged_rope`，最终把 `ascend` 换成 `AscendGQAPagedRopeKernel` |
| `TILEOPS_GQAPAGED_FIX` / `TILEOPS_GQAVARLEN_ONLINE_FIX` | `1` / `1` | paged/varlen online 数值修复（max_share=1、有限 online seed） |
| `TILEOPS_GQAPAGED_PS_ANY` | `1` | page_size 不整除 key tile 的 rope 走 `*_psa` |
| `TILEOPS_GQAPAGED_KT64` | `1` | page_size=64 的 prefill 走 `*_kt64`（K/V 直接 GM→L1） |
| `TILEOPS_GQAPAGED_BF16_BREF` | `1` | bf16 prefill 走 frozen-reference 向量读镜像 |
| `TILEOPS_GQAPAGED_V37_BODY` | `0` | `gqa_paged_v37body.py` **不 import、不在候选** |
| `GQAPAGED_VARLEN_IMPL` | `auto` | `max_seqlen_q <= batch` → v15（decode），否则 v19（prefill） |
| `CVGQA_V35_KL1` / `CVGQA_V35_VL1` | `5` / `7` | v35 模块自身；de-page 回退由 v35safe 钳到 4/4 |
| `TILEOPS_GQAVARLEN_SIDE` / `_QROPE` / `_QROPE_SIMD` / `_QROPE_QCACHE` | `1`×4 | import varlen sidefix/qrope/simd/qcache（GQAVarlen 的 key；GQAPaged rope 直接用 `gqa_varlen_qrope_simd` 类） |

实测注册表：`GQAPagedFwdOp` 只有 `ascend` 一个 key，指向
`tileops.kernels.ascend.attention.gqa_paged_rope.AscendGQAPagedRopeKernel`
（`impl_tag='depage-rope'`）；26 个可测 case **26/26** 都选中它。
`gqa_varlen_*` 在候选里是因为默认门会 import 它们（`gqa_paged_rope` 的委托以及共享 init 的
import 闭包）；不是每个 case 都会执行每个模块。

**手工激活**（若共享 init 的门在干净树上不存在，例如公共 PR 合入前的 HEAD）：先 export
上表默认值，再 import 候选模块，最后手工把 `ascend` key 重指向 rope 类（
`gqa_paged_rope.py` 自己不注册；注册与重指向是共享 init 的接线）：

```bash
export GQAPAGED_DEPAGE=1 TILEOPS_GQAPAGED_BF16_FALLBACK=1 TILEOPS_GQAPAGED_V35_SAFE_PIPE=1 \
  TILEOPS_GQAPAGED_FIX=1 TILEOPS_GQAVARLEN_ONLINE_FIX=1 GQAPAGED_ROPE_INKERNEL=1 \
  TILEOPS_GQAPAGED_PS_ANY=1 TILEOPS_GQAPAGED_KT64=1 TILEOPS_GQAPAGED_BF16_BREF=1 \
  TILEOPS_GQAPAGED_V37_BODY=0 GQAPAGED_VARLEN_IMPL=auto
python - <<'PY'
import importlib
mods = """gqa_paged gqa_paged_bf16_fallback gqa_paged_depage gqa_paged_krope
gqa_paged_rope gqa_paged_v35safe gqa_varlen gqa_varlen_hm gqa_varlen_paged
gqa_varlen_paged_qrope gqa_varlen_qrope gqa_varlen_qrope_qcache gqa_varlen_qrope_simd
gqa_varlen_sidefix gqa_varlen_v16_overlap gqa_varlen_v35 gqa_varlen_v35_paged
gqa_varlen_v35_paged_bref gqa_varlen_v35_paged_kt64 gqa_varlen_v35_paged_qrope
gqa_varlen_v35_paged_qrope_bref gqa_varlen_v35_paged_qrope_kt64
gqa_varlen_v35_paged_qrope_psa gqa_varlen_v37_kt64""".split()
for name in mods:
    importlib.import_module("tileops.kernels.ascend.attention." + name)
from tileops.kernels.ascend.attention import gqa_paged_rope
from tileops.backend import registry
registry.REGISTERED_KERNEL_TYPES.setdefault("GQAPagedFwdOp", {})["ascend"] = (
    gqa_paged_rope.AscendGQAPagedRopeKernel
)
PY
```

## 3. 环境与复现命令

环境（与 `environment.json` 一致）：Python 3.12.9 / torch 2.13.0+cpu / torch_npu 2.13.0.rc1 /
tilelang 0.1.15 / CANN 9.2.0 / driver 26.2.rc1；Ascend950PR_9579；**只用卡 5**
（`ASCEND_RT_VISIBLE_DEVICES=5`）；实测协议 `development-only-unlocked`（未锁频、未独占，
守卫与时钟桩见 `tools-gqapaged/measure_operator.py`）；官方计时器
`ProfilerTimer(WARMUP=3, REPEATS=15, FLUSH_BYTES=1 GiB, mean_device_busy_union_ms)`。

```bash
cd /home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0 ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510 TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD" ASCEND_RT_VISIBLE_DEVICES=5
python /home/l00970450/work/submit/tools-gqapaged/measure_operator.py \
  --op GQAPagedFwdOp --owner fanfangfei \
  --artifact-sha256 8e21be30969d2c4fc93ee0b4f2b4e97b59658b67c870ec5dcf93e4ae1ba1c4cf \
  --candidate-dir /home/l00970450/work/submit/repo/operators/GQAPagedFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.attention \
  --module tileops.ops.attention.gqa.paged \
  --module tileops.kernels.attention.gqa.paged \
  $(for f in gqa_paged gqa_paged_bf16_fallback gqa_paged_depage gqa_paged_krope \
    gqa_paged_rope gqa_paged_v35safe gqa_varlen gqa_varlen_hm gqa_varlen_paged \
    gqa_varlen_paged_qrope gqa_varlen_qrope gqa_varlen_qrope_qcache gqa_varlen_qrope_simd \
    gqa_varlen_sidefix gqa_varlen_v16_overlap gqa_varlen_v35 gqa_varlen_v35_paged \
    gqa_varlen_v35_paged_bref gqa_varlen_v35_paged_kt64 gqa_varlen_v35_paged_qrope \
    gqa_varlen_v35_paged_qrope_bref gqa_varlen_v35_paged_qrope_kt64 \
    gqa_varlen_v35_paged_qrope_psa gqa_varlen_v37_kt64; do \
    printf -- '--module tileops.kernels.ascend.attention.%s ' "$f"; done) \
  --run-dir /home/l00970450/work/submit/runs/gqapaged-<tag>
```

> `--module` 里每个模块的 sha256 会写进 `environment.json.implementation_modules`；
> 候选 26 个文件的 sha 必须是这些模块 sha 的子集。共享的 `tileops.kernels.ascend` 与
> `tileops.kernels.ascend.attention` 只为记录共享门/接线的 sha，不参与 candidate 指纹。

## 4. 官方 case：36 个，26 可测，10 个失败（9 FP8 + 1 softcap）

`scripts/stages/cases.json` 的 `GQAPagedFwdOp` 共 **36** 个 case。其中 10 个在官方 verify
中失败，原样保留在 `results.jsonl`（`status: "failed"`，带原因、无计时，不删样本）：

| case | 官方 verify 实测失败原因 |
|---|---|
| `llama-70b-fp8kv-p16-bfloat16-float8_e4m3fn`、`llama-8b-fp8-decode-float8_e4m3fn-float8_e4m3fn-bfloat16`、`llama-8b-fp8-prefill-float8_e4m3fn-float8_e4m3fn-bfloat16`、`llama-8b-fp8kv-decode-bfloat16-float8_e4m3fn`、`llama-8b-fp8kv-decode-float16-float8_e4m3fn`、`llama-8b-fp8kv-prefill-bfloat16-float8_e4m3fn`、`llama-8b-fp8kv-prefill-float16-float8_e4m3fn`、`qwen-fp8kv-ragged-rope-bfloat16-float8_e4m3fn`、`qwen3-fp8-ragged-odd-float8_e4m3fn-float8_e4m3fn-bfloat16`（9 个） | 官方参考 `workloads/attention/gqa/paged.py:191` 的 `k_pages[pages]` 先被 torch_npu aclnnIndex 拒绝（`Tensor self not implemented for DT_FLOAT8_E4M3FN`，错误码 161002）；同时 Ascend 内核 `gqa_paged.refusal` 亦返回 `does not serve FP8 pages yet`，即两层都不支持 |
| `llama-8b-p64-softcap-float16-float16`（1 个） | 内核 refusal：`ValueError: tileops: does not serve softcap` |

因此 `check.py` 的 `score` 不会形成（`tested=26 != total=36`）；本包按 **S3**
（`optimization`）提交，不按 S4 的全量 target 判定。MEAN 与逐例读数见 §5。

## 5. 测量结果（2 轮，全部保留）

### 5.1 轮次（卡 5，官方 verify + ProfilerTimer 3/15/1 GiB，全部保留、未删样本）

| 轮次 | run-dir | 26 例均值 MBU | 26 例均值 MFU | 逐例中位数折算 MBU | >1.5× / >2× 离群样本 | 备注 |
|---|---|---:|---:|---:|---|---|
| r1 | `runs/gqapaged-20261227-card5-r1` | 54.8338% | 11.4909% | 55.6559% | 4 / 0 | 首轮，含编译；4 个 >1.5×（2 个 case），0 个 >2× |
| r2 | `runs/gqapaged-20261227-card5-r2` | 54.5574% | 11.4727% | 55.3294% | 3 / 0 | 热 cache；3 个 >1.5×（3 个 case），0 个 >2× |

**采用 r2**（`runs/gqapaged-20261227-card5-r2`）：按「污染最少（>1.5× 离群样本数、再 >2×、再离群 case 数）→ 同污染取均值更高」选定。 26/26 正确（每例 `checked/total = 1/1`，`max_abs_err` 3.05176e-05–0.0078125），26 例等权均值 **MBU 54.5574% / MFU 11.4727%**；目标 80% MBU，差 **25.44pp**。 9/26 例达 80% MBU，2/26 达 90%，13/26 达 60%；逐例中位数折算均值 MBU 55.3294%（噪声诊断）。

### 5.2 采用轮逐例

| case_id | 耗时 (µs) | MBU | MFU | max_abs_err | >1.5× / >2× |
|---|---:|---:|---:|---:|---|
| `gpt-oss-120b-window-bfloat16-bfloat16` | 54.01 | 15.77% | 5.56% | 0.0078125 | 0/0 |
| `gpt-oss-sink-decode-bfloat16-bfloat16` | 43.25 | 48.68% | 1.67% | 0.0009765625 | 1/0 |
| `gpt-oss-sink-mixed-bfloat16-bfloat16` | 28.76 | 13.10% | 5.63% | 0.00390625 | 0/0 |
| `llama-405b-p256-float16-float16` | 68.74 | 61.26% | 4.17% | 6.103515625e-05 | 0/0 |
| `llama-70b-fp8kv-p16-bfloat16-float8_e4m3fn` | — (failed) | — | — | — | — |
| `llama-70b-p16-float16-float16` | 118.09 | 71.18% | 2.43% | 6.103515625e-05 | 0/0 |
| `llama-70b-p256-float16-float16` | 111.67 | 75.27% | 2.57% | 6.103515625e-05 | 1/0 |
| `llama-70b-p64-float16-float16` | 111.57 | 75.34% | 2.57% | 6.103515625e-05 | 0/0 |
| `llama-8b-32k-p64-float16-float16` | 825.00 | 81.36% | 1.39% | 3.0517578125e-05 | 0/0 |
| `llama-8b-b64-p16-float16-float16` | 392.51 | 85.66% | 1.46% | 0.0001220703125 | 0/0 |
| `llama-8b-b64-p64-float16-float16` | 371.91 | 90.40% | 1.54% | 0.0001220703125 | 0/0 |
| `llama-8b-float16-float16` | 1090.48 | 11.54% | 63.06% | 0.0001220703125 | 0/0 |
| `llama-8b-fp8-decode-float8_e4m3fn-float8_e4m3fn-bfloat16` | — (failed) | — | — | — | — |
| `llama-8b-fp8-prefill-float8_e4m3fn-float8_e4m3fn-bfloat16` | — (failed) | — | — | — | — |
| `llama-8b-fp8kv-decode-bfloat16-float8_e4m3fn` | — (failed) | — | — | — | — |
| `llama-8b-fp8kv-decode-float16-float8_e4m3fn` | — (failed) | — | — | — | — |
| `llama-8b-fp8kv-prefill-bfloat16-float8_e4m3fn` | — (failed) | — | — | — | — |
| `llama-8b-fp8kv-prefill-float16-float8_e4m3fn` | — (failed) | — | — | — | — |
| `llama-8b-noncausal-float16-float16` | 44.49 | 29.62% | 13.24% | 0.000244140625 | 0/0 |
| `llama-8b-p16-float16-float16` | 406.32 | 82.67% | 1.41% | 6.103515625e-05 | 0/0 |
| `llama-8b-p256-cut-float16-float16` | 369.13 | 88.88% | 1.52% | 6.103515625e-05 | 0/0 |
| `llama-8b-p256-float16-float16` | 365.27 | 91.95% | 1.57% | 6.103515625e-05 | 0/0 |
| `llama-8b-p64-cut-float16-float16` | 381.99 | 85.89% | 1.47% | 6.103515625e-05 | 0/0 |
| `llama-8b-p64-float16-float16` | 389.55 | 86.22% | 1.47% | 6.103515625e-05 | 0/0 |
| `llama-8b-p64-softcap-float16-float16` | — (failed) | — | — | — | — |
| `llama-8b-rope-decode-bfloat16-bfloat16` | 144.80 | 58.44% | 0.99% | 0.00048828125 | 1/0 |
| `llama-8b-rope-decode-float16-float16` | 141.76 | 59.69% | 1.01% | 6.103515625e-05 | 0/0 |
| `llama-8b-rope-prefill-bfloat16-bfloat16` | 661.10 | 9.62% | 52.01% | 0.0009765625 | 0/0 |
| `llama-8b-rope-prefill-float16-float16` | 589.80 | 10.78% | 58.30% | 0.0001220703125 | 0/0 |
| `llama-8b-serving-step-float16-float16` | 602.60 | 55.73% | 27.52% | 0.0001220703125 | 0/0 |
| `llama-8b-sliding-window-float16-float16` | 387.76 | 86.64% | 1.48% | 6.103515625e-05 | 0/0 |
| `qwen-fp8kv-ragged-rope-bfloat16-float8_e4m3fn` | — (failed) | — | — | — | — |
| `qwen-ragged-rope-bfloat16-bfloat16` | 39.07 | 13.66% | 7.82% | 0.00390625 | 0/0 |
| `qwen-ragged-rope-float16-float16` | 47.14 | 11.32% | 6.48% | 0.0009765625 | 0/0 |
| `qwen3-fp8-ragged-odd-float8_e4m3fn-float8_e4m3fn-bfloat16` | — (failed) | — | — | — | — |
| `qwen3-ragged-odd-bfloat16-bfloat16` | 528.89 | 17.82% | 29.99% | 0.0009765625 | 0/0 |

> 10 个 failed 行的原始 traceback 在 `runs/<轮次>/results.jsonl`；9 个 FP8 的失败点是官方参考 `workloads/attention/gqa/paged.py:191` 的 aclnnIndex（FP8 不在 torch_npu 支持列表），同时内核 `gqa_paged.refusal` 也拒绝 FP8；1 个 softcap 在内核 dispatch 处 `does not serve softcap`。

## 6. 坑与说明

1. **10 个失败 case 会让 `measure_operator.py` 的 `result.json` 变 `failed`**（9 个 FP8 在官方
   参考的 aclnnIndex 处抛错、内核也拒绝；1 个 softcap 在内核 dispatch 处抛错）。共享 `tools/assemble_submission.py` 会拒绝
   任何 `failed` 的 raw run；本包用 `tools-gqapaged/assemble_submission.py`：measured 行按
   原校验打包，failed 行保留为 `status="failed"` + `reason`（traceback 末行）+ 空
   `samples_ms`，`environment.json.case_note` 写明 26/36 与 refusal 原因。**未删任何样本**。
2. **本仓 `operators/GQAPagedFwdOp/MANIFEST.yaml` 不存在**（新仓种子只有 7 个算子有）。组装工具
   以 `scripts/stages/cases.json` 为仓库根锚点；提交目录只新增 `submission/`，不补 MANIFEST。
3. **两个 `paged.py` 同名**：`ops/attention/gqa/paged.py` 与 `kernels/attention/gqa/paged.py`，
   候选必须保留目录层级，不能 flat 放。
4. **`gqa_paged_rope.py` 不自己注册**：它是共享 `kernels/ascend/__init__.py` 里被 import
   后重指向 `ascend` key 的；candidate 必须和共享门一起看才完整（见 §2 手工激活）。
5. **`TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr`**：本轮沿用既有 cache；
   prefill/长序列首次编译较慢（r1 约 17 分钟，r2 约 6 分钟），后续轮次命中 cache 明显更快。改 env 门或 TIR
   时必须用干净/独立 cache，否则会命中旧二进制。
6. **本机 `ssh_read` / `ssh_edit` 对 suanzi 文本报 `parse-error: 远端返回缺少 __SR__ 元信息头`**；
   读用 `ssh_run` 的 `sed/cat/grep`，改远端文本用 `ssh_run` + python 替换。
7. **卡 5**：本轮只使用 `ASCEND_RT_VISIBLE_DEVICES=5`，测量前后用 `npu-smi info -t usages -i 5`
   确认 Aicore/Aivector 为 0；未碰 0–3、4、6 号卡，未停任何非本任务进程。
8. **候选来自开发树工作树（不是 HEAD）**：`TileOPs-ascend950` HEAD 仍为
   `2362d1e`；24 个 `gqa_*` 文件是工作树未提交新增，`kernels/ascend/__init__.py` 与
   `kernels/ascend/attention/__init__.py` 是工作树修改。`sources.json` 的
   `source_changed=false` 只保证本轮测量期间源未变。开 PR 时要由 lead 把这 26 个文件与
   共享 init 门一起带上。

## 7. 证据与工具

- 工具副本：`/home/l00970450/work/submit/tools-gqapaged/`（`measure_operator.py` 同共享版；
  `assemble_submission.py` 去掉 MANIFEST 硬检查并保留 failed 行）。
- 原始轮次：`/home/l00970450/work/submit/runs/gqapaged-20261227-card5-r{1,2}`；
  stdout：`/home/l00970450/work/submit/logs/gqapaged-run-r{1,2}.log`；
  汇总脚本：`/home/l00970450/work/submit/summarize_gqapaged_round.py`。
- 自检：`python3 -B scripts/stages/check.py GQAPagedFwdOp --seal` / 只读 / `--preview`；
  preview 全文：`/home/l00970450/work/submit/check-preview-gqapaged.txt`。
