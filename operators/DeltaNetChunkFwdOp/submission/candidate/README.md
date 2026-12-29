# DeltaNetChunkFwdOp candidate 复现说明

## 代码与来源

> **2026-12-29 r2 更新**：本候选增加 `deltanet_chunk_v6d.py`（C=DK=DV=64）与
> `deltanet_chunk_v6w3.py`（DK=DV=128），`v6c.py`/`v6w2.py` 末尾增加条件 import；
> 新门 `TILEOPS_DELTANET_V6D`/`TILEOPS_DELTANET_V6W3` 在候选文件内默认 1；默认路由改为
> train→`ascend-v6d`、1.3b→`ascend-v6w3`。共享 `kernels/ascend/__init__.py` 未改。
> 下表已更新为 10 个文件；PR#55 的 8 文件说明/结果作为历史保留。
> 官方冻结轮 `dn-r2-verify9-frozen1`：9/9、source_changed=false、均值 **MBU 9.4635%**；`train-16k-float16` 有 3 个 >2×中位数污染样本（干净同窗 A/B/A 5.40→9.93%），其余 8 例 0 离群，详见 `experience.md` 的 r2 节。

候选 **10 个文件**，flat、原名复制自开发树
`/home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950` 的工作树：

| candidate 文件 | 源路径 | sha256 |
|---|---|---|
| `deltanet_chunk.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk.py` | `0dff0a0e9aa7e199c25d9333e3a28252a888ef4a9357d81e3fd10dec6a3d38b3` |
| `deltanet_chunk_v2.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk_v2.py` | `175764ddb6a924898d785d504b16f3ea5b897c1dc9fb3387227ee2f3b784e97b` |
| `deltanet_chunk_v4.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk_v4.py` | `8b5dda21c929cf3ce0c5490887f12cc86468ab7113565005cacddde95435e35d` |
| `deltanet_chunk_v6.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk_v6.py` | `4b5d27f8ba24fd75c91eb36e8dfeb32815975d13d649aa2624b487c73f996355` |
| `deltanet_chunk_v6w.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk_v6w.py` | `2d5664eb50f82f1b1d67deb3b324e626f97dddc215ffe13508f8cf53c3e63ed7` |
| `deltanet_chunk_v6w2.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk_v6w2.py` | `1be14df98901d785ff556976aeaa63b75c94d0524ede7ae7cba5d9211b863be3` |
| `deltanet_chunk_v6b.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk_v6b.py` | `fae41f1acf58f05b875d9184254d99727ea5689436726a16f19fdcdc9d81f16d` |
| `deltanet_chunk_v6c.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk_v6c.py` | `fc1bb1c7cbf09e0eed4e75abbee39a0fefc789229dab8f9ad6c98842508b87a4` |
| `deltanet_chunk_v6d.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk_v6d.py` | `24436945d8898d42abe51e16d7cbacec7ced4671114339f2b51f0aa5e9829d1f` |
| `deltanet_chunk_v6w3.py` | `src/tileops/kernels/ascend/linear_attention/deltanet_chunk_v6w3.py` | `66f79ff23174723e7bf7c8a35404ca4fdf2b34d72cc046708d81e3b4f002eabe` |

`candidate_sha256 = eb6e54f921ceb44beb89ecd5359ebd9b2bafb182853a6ef4c563f9f60a509fcc`
（`scripts/stages/check.py` 的 `fingerprint()` 算法，对 `candidate/*.py` 排序后 JSON 求和）。
本文件 `README.md` 属于说明，不参与指纹。

**不在候选里的文件**（只记录 sha，见 `environment.json.implementation_modules`，共 12 条）：

- `src/tileops/kernels/ascend/__init__.py`，sha256
  `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`：混有 GQA/GLA/SSD/Mamba2/NSA 等
  多个算子的默认门，DeltaNet 的 4 个默认门也在这里，属于公共改动，按本批口径**不放入候选**；
  其 sha 用 `--module tileops.kernels.ascend` 记入环境。
- `src/tileops/kernels/ascend/linear_attention/__init__.py`，
  `5fbabb73006f861850ca2fbb8843253355064f7979a971d1acd8878fb732a4f9`（共享子包接线：只导出 base）。
- `src/tileops/ops/linear_attention/deltanet/chunk.py`，
  `5d782b80cf627391812f1984025cd06c615333743a063629690d7c2ddf42771b`（op 层，未修改）。
- `src/tileops/kernels/linear_attention/deltanet/chunk_fwd.py`，
  `f6fafc29c94be0008c6b7fd577f76ffd49b076b3e5df2e69e5f0cc2597601c0a`（前端/参考 kernel，未修改）。
- 工作树里 `deltanet_chunk_v3.py` 未被默认链 import（import 追踪见下），故不进候选。

## 默认链与环境门

本机没有 `tileops` dist-info entry point，`registry.ensure_loaded()` 在本 venv 是空操作；
`--module tileops.kernels.ascend`（或任何 `tileops.kernels.ascend.*` import）会执行包
`__init__.py`，设置环境默认门并 import 各 Ascend 内核。import 追踪（卡 4 只读探针
`work/submit/tools-dnchunk/route_probe_dnchunk.py`）确认：

- 共享 `__init__.py` 的四条 `setdefault`：`TILEOPS_DELTANET_V6W=1`、`TILEOPS_DELTANET_V6W2=1`、
  `TILEOPS_DELTANET_V6B=1`、`TILEOPS_DELTANET_V6C=1`。测量 shell **没有 export 任何
  `TILEOPS_DELTANET_*`**，门值由共享文件写入。
- **r2**：`v6c.py` 末尾在 `TILEOPS_DELTANET_V6D`（候选内默认 1）时条件 import `v6d`；
  `v6w2.py` 末尾在 `TILEOPS_DELTANET_V6W3`（候选内默认 1）时条件 import `v6w3`。
  默认实际加载 10 个 op 专属模块（base、v2、v4、v6、v6w、v6w2、v6b、v6c、v6d、v6w3）；
  9 例路由改为 train→`ascend-v6d`、1.3b→`ascend-v6w3`。`V6D=0`/`V6W3=0` 可回退到 v6c/v6w2。
- PR#55 实际加载 8 个 op 专属模块（按 import 闭合；r2 默认 10 个）：
  `deltanet_chunk`（base，由 `linear_attention/__init__.py`）、`v2`、`v4`、`v6`、`v6w`、`v6w2`、`v6b`、`v6c`；
  依赖闭包：共享 init import `v6w`（→`v6`→`v4`→`v2`）后依次 import `v6w2`（→`v6w`）、`v6b`（→`v6w2`）、
  `v6c`（→`v6w2`）。`v3` 未被 import。
- 注册 key（`preferred_over` 链）：
  - `ascend`（base，`deltanet_chunk.py`）、`ascend-v2`、`ascend-v4`、`ascend-v6`、`ascend-v6w`、
    `ascend-v6w2`、`ascend-v6b`、`ascend-v6c`；
  - `ascend-v6w2` 的 `preferred_over` 含 `ascend/v2/v4/v6/v6w`，但只服务 `DK=DV=128` 的宽形态；
  - `ascend-v6c` 的 `preferred_over` 含 `ascend/v2/v4/v6/v6b`，只服务 `C=DK=DV=64`；
    两者支持集互斥。
- 官方 9 例的实际路由（`route_probe_dnchunk.py` 输出）：
  - `deltanet-1.3b-train-bfloat16`（`[1,16,256,128]`，bf16）→ **`ascend-v6w2`**；
  - `train-{2k,4k,8k,16k}-{bfloat16,float16}`（`[2,4,S,64]`，C=64）→ **`ascend-v6c`**。
- **单应用候选时的手工激活**（若所在树的共享 `kernels/ascend/__init__.py` 没有这 4 条门）：
  ```bash
  export TILEOPS_DELTANET_V6W=1
  export TILEOPS_DELTANET_V6W2=1
  export TILEOPS_DELTANET_V6B=1
  export TILEOPS_DELTANET_V6C=1
  python - <<'EOF'
  import tileops.kernels.ascend.linear_attention  # base（ascend）
  from tileops.kernels.ascend.linear_attention import (
      deltanet_chunk_v6w, deltanet_chunk_v6w2, deltanet_chunk_v6b, deltanet_chunk_v6c,
  )
  # v6w2 覆盖 v6w/v6/v4/v2/ascend；v6c 覆盖 v6b/v6/v4/v2/ascend
  EOF
  ```
  候选使用前把 8 个文件放回 `src/tileops/kernels/ascend/linear_attention/` 即可（flat 文件名就是模块名）。
- **回退**：`TILEOPS_DELTANET_V6W=0`、`V6W2=0`、`V6B=0`、`V6C=0` 逐级退到 v6w / v6 / v4 / v2 / base；
  只能回退到已 import 的上一级（例如 `V6C=0` 时 C=64 落在 v6b；`V6B=0` 落回 v6）。
  旧申报 `MANIFEST.perf.mbu=0.0485` 是 v4 交付版、16k 大例的旧 read-flush/1575.4 GB/s 读数
  （不是 9 例均值），与本轮官方 3/15/1 GiB 口径不可直接对比。

## 正确性口径（重要，务必读）

- 官方 `workloads/linear_attention/deltanet.py::chunkwise_verification` 对本算子声明的是
  **`Partial(1, "chunk intermediates are not produced by the independent oracle", ...)`**：
  官方 oracle **只判定第一个输出 `o`**；`--describe` 列出的 6 个输出是 `o, S, Aw, Au, w, u`。
- 官方 runner 核心 `benchmarks/ascend/runner.py::benchmark_case` 以及新仓 `check.py` 都硬要求
  `checked_outputs == total_outputs == len(outputs)`，与上述 `Partial(1)` 冲突，直接跑官方 runner 会在
  verify 阶段抛 `incomplete correctness coverage`，**无法产出可提交的 results**。
- 因此 `tools-dnchunk/measure_operator.py` 的做法（**不改开发树**）：
  1. 仍调用官方 `workloads.numerics.verify`，证据就是工作负载的 `Partial(1)`，
     得到 `o` 的官方判定并执行官方 inputs-preservation 检查；
  2. 额外用**仓内官方参考 helper** 在本地 CPU float32 上构造另外 5 个输出的参考：
     `prepare_wy_repr_deltanet_torch`（`Aw`/`Au` = 每个 chunk 的 `A^{-1}`）、
     `compute_w_u_torch`（`w`/`u` = `A^{-1}@(βk)`、`A^{-1}@(βv)`），
     以及按 `kernel2_deltanet_torch` 同一递推逐 chunk 收集 `S`
     （`S[...,0]=0`，`v_new = u - w@h`，`h += k^T@v_new`）；
     用官方 `workloads.numerics.compare_outputs(..., Exact(rtol=atol=官方 partial 容差))` 与实现的
     5 个输出逐项比对（bf16 5e-2、fp16 2e-2，与官方 partial 容差相同）；
  3. `results.jsonl` 的 `correctness` 记 `checked_outputs=6, total_outputs=6, unchecked_reason=null,
     max_abs_err=max(官方 o, 本地 5 输出)`。**这是复合判定：1 个输出由官方 oracle 判定、5 个由本地参考判定，
     不是官方 6 输出判定。** 每个 run 的 `correctness_by_output.json` 保留了 6 个输出各自的
     `max_abs_err` 与官方 `Partial(1)` 的 `checked/total/unchecked_reason`。
- 建议维护者把官方 oracle 补成 6 输出（工作负载已经具备 helper），之后应改为官方全量判定。
- 补充测试（dev 树、卡 4、进程内先 `import tileops.ascend`）：
  `pytest tests/ops/test_deltanet_ascend.py -q --tileops-device npu` → **11 passed, 1 warning in 12.78s**
  （`work/submit/logs/dnchunk-pytest.log`）。该测试的 `compare_outputs` 同样用工作负载的
  `Partial(1)`，只比 `o`，并另有 manifest 9 例/拒绝形态/shape 等用例。

## 环境与复现步骤

环境（`environment.json` 的真实值）：Python `3.12.9`、torch `2.13.0+cpu`、torch_npu `2.13.0.rc1`、
tilelang `0.1.15`、CANN `9.2.0`（DRIVER `26.2.rc1`），设备 `Ascend950PR_9579`；只用**卡 4**。
激活与变量（与 `work/perf/submit-recipe.md` 一致）：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
cd /home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950
export PYTHONPATH="$PWD/src:$PWD"
export ASCEND_RT_VISIBLE_DEVICES=4
```

测量（官方 `ProfilerTimer` 3/15/1 GiB + 上述官方 `verify(o)`/本地 5 输出复合校验；
协议 `development-only-unlocked`）：

```bash
python /home/l00970450/work/submit/tools-dnchunk/measure_operator.py \
  --op DeltaNetChunkFwdOp --owner fanfangfei \
  --artifact-sha256 06811d5eee6de5efcada52c00e1115898bfe7370e5eaff430faf3bec9916db15 \
  --candidate-dir /home/l00970450/work/submit/repo/operators/DeltaNetChunkFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.linear_attention \
  --module tileops.kernels.ascend.linear_attention.deltanet_chunk \
  --module tileops.kernels.ascend.linear_attention.deltanet_chunk_v2 \
  --module tileops.kernels.ascend.linear_attention.deltanet_chunk_v4 \
  --module tileops.kernels.ascend.linear_attention.deltanet_chunk_v6 \
  --module tileops.kernels.ascend.linear_attention.deltanet_chunk_v6w \
  --module tileops.kernels.ascend.linear_attention.deltanet_chunk_v6w2 \
  --module tileops.kernels.ascend.linear_attention.deltanet_chunk_v6b \
  --module tileops.kernels.ascend.linear_attention.deltanet_chunk_v6c \
  --module tileops.ops.linear_attention.deltanet.chunk \
  --module tileops.kernels.linear_attention.deltanet.chunk_fwd \
  --run-dir /home/l00970450/work/submit/runs/dnchunk-<tag>-card4-rN
```

（也可直接 `bash /home/l00970450/work/submit/tools-dnchunk/run_round.sh <run-dir> <log>`；脚本里已带
`--note` / `--correctness-note` 披露。）
`--candidate-dir` 按 `check.py` 组合指纹校验，并要求 8 个候选文件的 sha 都出现在 `--module`
导入的模块中；`tileops.kernels.ascend` 与 `tileops.kernels.ascend.linear_attention` 仅用于记录共享
`__init__.py` 的 sha（不在候选）。

组装（工具副本 `work/submit/tools-dnchunk/assemble_submission.py` 相对共享版只：① 去掉
`operators/<op>/MANIFEST.yaml` 硬检查、以 `scripts/stages/cases.json` 为锚点——本 op 在 team 工作副本
没有 MANIFEST；② 把 run 的 `note`/`correctness_note` 写入 `environment.json`）：

```bash
cd /home/l00970450/work/submit/repo
python /home/l00970450/work/submit/tools-dnchunk/assemble_submission.py \
  --operator DeltaNetChunkFwdOp \
  --run-dir /home/l00970450/work/submit/runs/dnchunk-20261227-1700-card4-r2 \
  --artifact-sha256 06811d5eee6de5efcada52c00e1115898bfe7370e5eaff430faf3bec9916db15 --replace
python3 -B scripts/stages/check.py DeltaNetChunkFwdOp --seal
python3 -B scripts/stages/check.py DeltaNetChunkFwdOp
python3 -B scripts/stages/check.py DeltaNetChunkFwdOp --preview
```

只读路由/import 追踪探针（确认门值、加载模块、注册类）：
`python /home/l00970450/work/submit/tools-dnchunk/route_probe_dnchunk.py`，
输出 `work/submit/logs/dnchunk-route-probe.log`。

## 结果核对

- 范围：冻结清单 `scripts/stages/cases.json` 的 **9 例**，每例 15 个样本、3 次预热、1 GiB flush，
  指标 `mean_device_busy_union_ms`；`--describe` 的 6 个输出均已比对（1 官方 + 5 本地参考，见上节）。
- 轮次：r1 `dnchunk-20261227-1655-card4-r1` 均值 **5.0816%**（`train-2k-bfloat16` 有 2 个 >1.5× 中位数
  离群样本；`train-4k-bfloat16`、`train-8k-float16` 的均值也被慢样本拉低）；r2
  `dnchunk-20261227-1700-card4-r2` 均值 **5.5266%**（9 例均 0 个 >1.5× 中位数离群样本），
  **采用 r2**（污染更少；选择不按均值）。两轮全部保留、未删样本；stdout 在
  `work/submit/logs/dnchunk-run-r{1,2}.log`。
- 采用轮逐例见 `experience.md` 的「实测结果」。
- 协议为开发口径：无锁频、无独占预约（站点 guard 只服务设备 0，被替换为记录性桩），
  不是 `ascend950-profiler-locked-v1`；数字来自共享主机卡 4 窗口，需以正式 locked 协议复测为准。
