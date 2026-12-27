# NSAVarlenFwdOp candidate（S3 optimization，2026-12-27，卡 5）

## 1. 来源（工作树 `TileOPs-ascend950`，HEAD `2362d1e` + 未提交改动）

`src/tileops` 下 8 个文件按相对路径放入本目录（sha256 与 `environment.json.implementation_modules` 一致）：

| candidate 路径 | 源路径（`TileOPs-ascend950/`） | 工作树状态 | sha256 |
|---|---|---|---|
| `ops/attention/nsa.py` | `src/tileops/ops/attention/nsa.py` | HEAD 未改 | `136926ad45821342db0934037ec70b58b768f734e7755a2b3f8ced9d35b05e73` |
| `kernels/attention/nsa/varlen.py` | `src/tileops/kernels/attention/nsa/varlen.py` | HEAD 未改 | `066c05779931f94c6b9139a02fe3c305e282afa66fd7e86db49b95505253c8b5` |
| `kernels/ascend/attention/nsa_varlen_unified.py` | 同左 | 修改（M；+64 行，v3/v5/v8/v12 import 门） | `bad28c7388d857eeaa98ac79514926fe55062f10b2c09ee1dcba944397d2d040` |
| `kernels/ascend/attention/nsa_varlen_v3.py` | 同左 | 新增（??） | `77e65c07f47a0e6ae07c6fe7a74772ed9b7e00eb3708e1dc041739d863e6c8cf` |
| `kernels/ascend/attention/nsa_varlen_v5.py` | 同左 | 新增（??） | `0c3493e3e1771e3ceeea3f820202145321ba2751e3add392736becf069fd46ed` |
| `kernels/ascend/attention/nsa_varlen_v8.py` | 同左 | 新增（??） | `44fa1bb1b38cc6d0a8c6246e247e38f6908367026b5584fad20eeef539d19f92` |
| `kernels/ascend/attention/nsa_varlen_v12.py` | 同左 | 新增（??） | `ed930b730758ce7d6dcc22c6d81f5ad7421614fef057bba4f9018112a434b5f5` |
| `kernels/ascend/attention/nsa_varlen_v17.py` | 同左 | 新增（??） | `4aed97b8f7477bae675de9f92312b866c70c5c59b2160d72f60773f969d0e572` |

multi-file `candidate_sha256 = fed344fba42ffa383f8f76b70169540b3432b45bf14799b3d7aa0f3b9358f2f9`（`check.py --seal` 计算；不含 README.md）。

**默认链未放在 candidate 的共享模块**（sha 已记入 `environment.json.implementation_modules`）：

| 模块 | sha256 | 说明 |
|---|---|---|
| `tileops.kernels.ascend`（`src/tileops/kernels/ascend/__init__.py`） | `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885` | M；含 `setdefault TILEOPS_NSA_CHUNK2=1` / `TILEOPS_NSA_FP16LC=1` 与 `import nsa_varlen_v17` 的门 |
| `tileops.kernels.ascend.attention`（`.../ascend/attention/__init__.py`） | `f75b1c03b8b9547cd65a0ec7bfe0b49d6698a2261e1443ddc477f9a24f037122` | M；+18 行是其他算子的 kernel imports；NSA 的 unified import 在 HEAD 已有 |
| `tileops.kernels.attention`（`.../kernels/attention/__init__.py`） | `dc5cc80fd1144c77aca4d0ba0a5fe9ea3929824df3c722d64ac73323e454899c` | HEAD 未改；包含 NSA 前端 |
| `tileops.kernels.ascend.attention.nsa_common` | `857161683483c3dba8bc18db0d9d1f226064d1432778cc01dae3a6951a869424` | M；2 行改动 `vdiv exact→ftz_true`（共享，PR 须带） |
| `tileops.kernels.ascend.attention.nsa_compressed_varlen` | `c66874b233eab7df2fe63ac0e1710e2818b62360703d3a174892e9cc91373f2f` | HEAD 未改；属 NSACompressedVarlenFwdOp，被 attention `__init__` 顺带加载 |
| `tileops.kernels.ascend.attention.nsa_topk_varlen` | `94407eba27785033fd338ac0572c65758df2645e65f0f79b0b182cc26a6cbba0` | HEAD 未改；属 NSATopKVarlenFwdOp，被顺带加载 |

## 2. 默认门与 dispatch（shell 未 export 任何 `NSA*`/`TILEOPS_NSA*` 时）

- `kernels/ascend/__init__.py`：`setdefault TILEOPS_NSA_CHUNK2=1`、`TILEOPS_NSA_FP16LC=1`，随后 `from ...attention import nsa_varlen_v17`。
- `nsa_varlen_unified.py`：`NSA_V3=1` → import v3；`NSA_V5=1` → v5；`NSA_V8=1` → v8；`NSA_V12=1` → v12；`NSA_V13=0`、`NSA_V7=0` 不加载；`nsa_varlen_p17.py` 仅在 `NSA_P17=1` 时注册，默认完全不 import。
- v17 的 `preferred_over` 包含 `ascend / ascend-v3 / ascend-v5 / ascend-v8 / ascend-v12`，因此 **4 个官方 case 全部命中 `ascend-v17`**（AscendNSAFwdVarlenV17Kernel；实测 `op.key_for` 与 run 日志 `[routed] ... chunk2=True fp16lc=True` 均确认）。

## 3. 手工激活（把 candidate 覆盖到干净树时）

```bash
cd TileOPs-ascend950
# 1) 覆盖 8 个 candidate 文件
cp <submission>/candidate/ops/attention/nsa.py src/tileops/ops/attention/nsa.py
cp <submission>/candidate/kernels/attention/nsa/varlen.py src/tileops/kernels/attention/nsa/varlen.py
cp <submission>/candidate/kernels/ascend/attention/nsa_varlen_*.py src/tileops/kernels/ascend/attention/
# 2) 共享 kernels/ascend/__init__.py 需要 v17 门（PR 时由公共改动带上）：
#    import os as _nsav17_os
#    _nsav17_os.environ.setdefault("TILEOPS_NSA_CHUNK2", "1")
#    _nsav17_os.environ.setdefault("TILEOPS_NSA_FP16LC", "1")
#    if ... == "1": from tileops.kernels.ascend.attention import nsa_varlen_v17
#    若共享文件没有该门：手工 import + 显式打开两个门
export TILEOPS_NSA_CHUNK2=1 TILEOPS_NSA_FP16LC=1 NSA_V3=1 NSA_V5=1 NSA_V8=1 NSA_V12=1
python -c "import tileops.ascend; from tileops.kernels.ascend.attention import nsa_varlen_v17"
# 3) 共享 nsa_common.py 的 vdiv ftz_true 改动（M，不在 candidate）需一并带上，否则读数不同
```

`preferred_over` 回退：`NSA_V12=0`→v8；`NSA_V8=0`→v5；`NSA_V5=0`→v3；`NSA_V3=0` 且 `TILEOPS_NSA_CHUNK2=0`、`TILEOPS_NSA_FP16LC=0`→unified base `ascend`。只关 `TILEOPS_NSA_FP16LC=0` 时 v17 仍由 `CHUNK2=1` 的门 import，fp16 `selected_blocks>1` 不再走 L0C 累积路径。

## 4. 环境与复现

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
export ASCEND_RT_VISIBLE_DEVICES=5          # 只用卡 5
cd /home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950
export PYTHONPATH="$PWD/src:$PWD"          # 本 venv 无 tileops dist/entry point，须显式 import 后端
python -B /home/l00970450/work/submit/tools-nsavarlen/measure_operator.py \
  --op NSAVarlenFwdOp --owner fanfangfei \
  --artifact-sha256 fed344fba42ffa383f8f76b70169540b3432b45bf14799b3d7aa0f3b9358f2f9 \
  --candidate-dir /home/l00970450/work/submit/repo/operators/NSAVarlenFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.attention \
  --module tileops.kernels.ascend.attention.nsa_common \
  --module tileops.kernels.ascend.attention.nsa_varlen_unified \
  --module tileops.kernels.ascend.attention.nsa_varlen_v3 \
  --module tileops.kernels.ascend.attention.nsa_varlen_v5 \
  --module tileops.kernels.ascend.attention.nsa_varlen_v8 \
  --module tileops.kernels.ascend.attention.nsa_varlen_v12 \
  --module tileops.kernels.ascend.attention.nsa_varlen_v17 \
  --module tileops.kernels.ascend.attention.nsa_compressed_varlen \
  --module tileops.kernels.ascend.attention.nsa_topk_varlen \
  --module tileops.kernels.attention \
  --module tileops.kernels.attention.nsa.varlen \
  --module tileops.ops.attention.nsa \
  --run-dir /home/l00970450/work/submit/runs/nsavarlen-20261227-card5-r1
# 第二轮把 run-dir 换为 ...-r2 重跑；两轮原始结果均保留。
```

驱动只调用官方 runner 核心：`benchmarks.ascend.runner.benchmark_case`（→ `workloads.numerics.verify`，官方 seed=`sha256("NSAVarlenFwdOp::<case_id>")[:4]` 小端）与 `benchmarks.ascend.timing.ProfilerTimer`（官方 3 warmup / 15 repeats / 1 GiB flush）；guard 换桩、无 clock lock，protocol 记为 `development-only-unlocked`（不是 `ascend950-profiler-locked-v1`）。

## 5. 用例（`scripts/stages/cases.json`，4 例全可测）

| case_id | batch/tokens/heads/heads_kv/dim/sel/block/is_causal/dtype | 采用轮 latency | MBU | MFU | max_abs_err |
|---|---|---|---|---|---|
| `prefill-4x2k-float16` | 4/8192/16/1/64/1/32/True/fp16 | 0.214122 ms | 10.4238% | 1.3145% | 0.001953125 |
| `prefill-2x4k-float16` | 2/8192/16/1/64/4/32/True/fp16 | 0.269929 ms | 8.2933% | 2.6394% | 0.001953125 |
| `prefill-noncausal-2x4k-float16` | 2/8190/16/1/64/4/32/False/fp16 | 0.268560 ms | 8.3408% | 2.6789% | 0.0009765625 |
| `prefill-ragged-bfloat16` | 2/1024/32/2/128/8/32/True/bf16 | 0.087275 ms | 12.8150% | 6.0745% | 0.015625 |

4/4 通过官方 verify（每例 `checked/total=1/1`）；官方容差 fp16 1e-3、bf16 1.6e-2。采用 r1 均值 **MBU 9.9682% / MFU 3.1768%**（目标 50%，差 40.03pp）；r2 均值 9.9781% / 3.1820%。两轮均无失败、无删除样本、`source_changed=false`。

## 6. 限制

- 该实现只服务 `_CONFIGURATIONS` 里这四个固定调用配置；其他 shape/dtype/是否 causal/scale 在 `refusal` 处拒绝。
- `TILEOPS_NSA_FP16LC=1` 的 fp16 `selected_blocks>1` 路径是 1 fp16 ulp 近似（frozen reference margin 8 + 延迟 epilogue），不是 bit-exact；若要求 bit-exact 需 `TILEOPS_NSA_FP16LC=0`。
- v17 的 import 门在共享 `kernels/ascend/__init__.py`，不在 candidate；公共 PR 必须同时带该门与 `nsa_common.py` 的 `vdiv` 改动。
- 测量是开发口径（guard 换桩、未锁频），不可直接与 S4 locked 协议的绝对读数或旧 31 例 read-flush/5 repeat 口径对比。
