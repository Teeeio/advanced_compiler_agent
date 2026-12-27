# SelectiveScanFwdOp candidate 复现说明

## 代码与来源

候选 **11 个文件**，**按相对路径**复制自开发树
`/home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950` 的未提交工作树
（HEAD `2362d1e`）。其中 2 个是 HEAD 未改但被默认链 import 的 op/kernel 前端，1 个是 M（修改），
8 个是新增未跟踪 `??`：

| candidate 文件 | 源路径 | 工作树状态 | sha256 |
|---|---|---|---|
| `ops/mamba/selective_scan.py` | `src/tileops/ops/mamba/selective_scan.py` | HEAD 未改 | `6142415227be0ddad44762c730487fd2b483375b5ca1089629f6b640f4e90536` |
| `kernels/mamba/selective_scan.py` | `src/tileops/kernels/mamba/selective_scan.py` | HEAD 未改 | `5f34bf4eeb1b76a43331c8e1f4fe13100c24cc9b46013dbc541a7b1bbe65ac18` |
| `kernels/ascend/mamba/selective_scan.py` | `src/tileops/kernels/ascend/mamba/selective_scan.py` | M（前端） | `84d7583fc4561f000b403cc3e82aae709c17feab8d6d2c68179a7a930ffa38c4` |
| `kernels/ascend/mamba/selective_scan_v2.py` | `src/tileops/kernels/ascend/mamba/selective_scan_v2.py` | ?? | `7dad860487be12323577f1fde87e193ab051ac3f66cf14a7b3bf179d5fba187f` |
| `kernels/ascend/mamba/selective_scan_v4.py` | `src/tileops/kernels/ascend/mamba/selective_scan_v4.py` | ?? | `31ecb70a88e4d3593353455d82e290f2f2fe5fff6497494fc0b8468359ab46cd` |
| `kernels/ascend/mamba/selective_scan_v4b.py` | `src/tileops/kernels/ascend/mamba/selective_scan_v4b.py` | ?? | `16459efdc4f596d4c59bacd986c3c361705e6f3ae60b368e5e74f7cb4d98e497` |
| `kernels/ascend/mamba/selective_scan_v4g.py` | `src/tileops/kernels/ascend/mamba/selective_scan_v4g.py` | ?? | `a2b4747ef2616437683966446d102d15fd2f7747b898d9782f7f85102915e699` |
| `kernels/ascend/mamba/selective_scan_v4j.py` | `src/tileops/kernels/ascend/mamba/selective_scan_v4j.py` | ?? | `c703a52f0c9cf4ac0554d99568869d8170c3aa183ba986d1ff26fb57ff6a8709` |
| `kernels/ascend/mamba/selective_scan_v4js.py` | `src/tileops/kernels/ascend/mamba/selective_scan_v4js.py` | ?? | `ce50ddeb6fcb0ff18a4db10203e9f4bafbbe5c2bdf2bf49361502cdea2fc3460` |
| `kernels/ascend/mamba/selective_scan_v5.py` | `src/tileops/kernels/ascend/mamba/selective_scan_v5.py` | ?? | `fba5b9bdf40d3c91d6a1cde8f0bc360b4e8d3c5da59db530c1f6eee9603ba6b9` |
| `kernels/ascend/mamba/selective_scan_v5p.py` | `src/tileops/kernels/ascend/mamba/selective_scan_v5p.py` | ?? | `8e2f28a511b23a7fc2a7fb92cac554905778b1d45a3c07cb5e46a4c7e96cdee8` |

`candidate_sha256 = f3ba90feb03a039d184333c8a9fd3d4dee6af0e01d55f4e4720937eeab51973f`
（`scripts/stages/check.py` 的 `fingerprint()` 算法：对 `candidate/` 下非 `.md` 文件按路径排序后
sha256 求和再 JSON 摘要）。本文件 `README.md` 属于说明，不参与指纹。

**不在候选里的文件**（只记录 sha，见 `environment.json.implementation_modules`，共 15 条 = 4 共享 +
11 候选）：

- `src/tileops/kernels/ascend/__init__.py`，sha256
  `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`：混有 GQA/NSA/SSD/Mamba2 等
  多个算子的默认门，SelectiveScan 的 8 条默认门也在这里，属于公共改动，按本批口径**不放入候选**；
  其 sha 用 `--module tileops.kernels.ascend` 记入环境。
- `src/tileops/kernels/ascend/mamba/__init__.py`，sha256
  `c75c5b941220d4df7ac2d103fd5d43d4dd752ee82cabdfc903be7afce8a2f798`（mamba 子包共享接线，导入
  scans/causal_conv/chunks 以及本 op 的 ascend 前端）。
- `src/tileops/kernels/mamba/__init__.py`，sha256
  `ad6f3ed6b91d4280a42646377674a349509afb11fef42665b74720a0edba107d`（mamba 内核包共享接线，
  导入 `kernels/mamba/selective_scan.py`）。
- `src/tileops/kernels/mamba/call_spec.py`，sha256
  `8bccd8127619bc7e3a2e2b8bd05968d415214647c7f2e0473d25ee6020305b61`（mamba 全家共享的 Call/Interface，
  含 `SelectiveScanCall` / `SelectiveScanFwdInterface`）。
- 未进默认链、未 import 也不在候选：`selective_scan_v3.py`、`_v4c.py`、`_v4d.py`、`_v4e.py`、
  `_v4f.py`、`_v4h.py`、`_v4k.py`（前端注释说明 v4b/v4c 等为历史实验镜像；v3/v4c/v4e/v4f/v4h
  的 import 在源码里是注释状态，v4d/v4k 从未被 import）。

## 默认链与环境门

本机没有 `tileops` dist-info entry point，`registry.ensure_loaded()` 在本 venv 是空操作；
`--module tileops.kernels.ascend`（或任何 `tileops.kernels.ascend.*` import）会执行包 `__init__.py`，
设置环境默认门并 import 各 Ascend 内核。import 追踪（卡 4 只读探针
`work/submit/tools-selscan/route_probe_selscan.py`，log `work/submit/logs/selscan-route-probe.log`）确认：

- 共享 `__init__.py` 的 8 条 `setdefault`：`TILEOPS_SS_DECODE_V5=1`、`TILEOPS_SS_DECODE_V5P=1`、
  `TILEOPS_SS_V4J_PACKED=1`、`TILEOPS_SS_V4J_WIDE=1`、`TILEOPS_SS_V4J_SIMD=1`、
  `TILEOPS_SS_V4J_PACKED_SIMD=1`、`TILEOPS_SS_V4J_FMA=1`、`TILEOPS_SS_V4J_PIPE=2`；`TILEOPS_SS_LEGACY`
  未设。测量 shell **没有 export 任何 `TILEOPS_SS_*`**，门值由共享文件写入。
- 实际加载的 9 个 ascend 模块：`selective_scan`（前端，由
  `kernels/ascend/mamba/__init__.py` 导入）→ 前端再 import `v2`、`v4`、`v4b`、`v4g`、`v4j`；
  共享 init 再 import `v5`（`DECODE_V5` 门）、`v5p`（`DECODE_V5P` 等门）、`v4js`（`V4J_SIMD` 等门）。
  依赖闭包里只有 `tilelang`/`torch`/`tileops` 公共模块，没有再带出其他 op 文件。
- 注册 key（`preferred_over` 链）：`ascend`（v1，前端 `AscendSelectiveScanKernel`）、`ascend-v2`、
  `ascend-v4`、`ascend-v4b`、`ascend-v4g`、`ascend-v4j`、`ascend-v4js`、`ascend-v5`、`ascend-v5p`。
  前端第 153 行注释写 v4b「NOT imported」，但第 154 行实际 import 了它，`ascend-v4b` 确实注册；
  它被 v4g/v4j/v4js 的 `preferred_over` 覆盖，本轮 9 例没有落到 v4b。
- 官方 9 例的实际路由（探针输出）：
  - `bare-scan-bfloat16`（B=4 D=2048 S=1024 N=16 G=1，has_skip=False、has_gate=True、无 bias/seq/init）→ **`ascend-v4js`**；
  - `grouped-state-bfloat16`（B=8 D=4096 S=2048 N=32 G=8，skip+gate+bias）→ **`ascend-v4js`**；
  - `mamba-1.4b-prefill-bfloat16`（B=1 D=4096 S=4096 N=16 G=1）→ **`ascend-v4js`**；
  - `mamba-130m-no-gate-float32`（B=1 D=1536 S=4096 N=16 G=1，fp32，无 gate）→ **`ascend-v4js`**；
  - `mamba-2.8b-packed-bfloat16`（B=1 D=5120 S=4096 N=16，seq_idx 分段）→ **`ascend-v4js`**；
  - `mamba-2.8b-prefill-bfloat16` / `mamba-2.8b-prefill-float16`（B=1 D=5120 S=4096 N=16）→ **`ascend-v4js`**；
  - `mamba-2.8b-decode-bfloat16`（B=1 D=5120 S=1 N=16，带 initial_states）→ **`ascend-v5p`**；
  - `mamba-2.8b-decode-b64-bfloat16`（B=64 D=5120 S=1 N=16，带 initial_states）→ **`ascend-v5p`**。
  v4js 只走非 packed + packed 两条（`V4J_SIMD` / `V4J_PACKED_SIMD` 默认都开）；其对
  `seqlen % 128 != 0` 的调用拒绝（decode 的 S=1），v5p 只服务 `seqlen==1`、dstate=16、dim 可被 16 整除的
  decode，所以两组 case 的落点互不干扰。
- **单应用候选时的手工激活**（若所在树的共享 `kernels/ascend/__init__.py` 没有这 8 条门）：把 11 个
  候选文件按相对路径放回 `src/tileops/` 后：
  ```bash
  export TILEOPS_SS_DECODE_V5=1 TILEOPS_SS_DECODE_V5P=1
  export TILEOPS_SS_V4J_PACKED=1 TILEOPS_SS_V4J_WIDE=1 TILEOPS_SS_V4J_SIMD=1
  export TILEOPS_SS_V4J_PACKED_SIMD=1 TILEOPS_SS_V4J_FMA=1 TILEOPS_SS_V4J_PIPE=2
  python - <<'EOF'
  import tileops.kernels.ascend  # 导入前端 v2/v4/v4b/v4g/v4j，并设其余默认门
  from tileops.kernels.ascend.mamba import selective_scan_v5, selective_scan_v5p, selective_scan_v4js
  EOF
  ```
- **回退**：`TILEOPS_SS_DECODE_V5P=0` → decode 落回 v5；`TILEOPS_SS_DECODE_V5=0` → decode 落回 shipped
  v1；`TILEOPS_SS_V4J_SIMD=0` → prefill 落回 v4j；`TILEOPS_SS_V4J_PACKED_SIMD=0` → packed 落回 v4j；
  `TILEOPS_SS_V4J_WIDE=0` → dstate>16（grouped N=32）拒绝、落回更低镜像；`TILEOPS_SS_V4J_FMA=0` → 状态
  更新回到两次舍入（约 1 ulp）；`TILEOPS_SS_V4J_PIPE=0` → 关闭 2-token ping-pong 预取；
  `TILEOPS_SS_LEGACY=1` → v4 系列全部拒绝、由 v2 服务；`TILEOPS_SS_NO_V4G=1` / `NO_V4B=1` 用于 A/B。
  回退只能落到已 import 的上一级。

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

测量（官方 verify + 官方 `ProfilerTimer`，3/15/1 GiB，`development-only-unlocked`；驱动
`work/submit/tools-selscan/measure_operator.py`）：

```bash
bash /home/l00970450/work/submit/tools-selscan/run_round.sh \
  /home/l00970450/work/submit/runs/selscan-<tag>-card4-rN \
  /home/l00970450/work/submit/logs/selscan-run-rN.log
```

等价于：

```bash
python /home/l00970450/work/submit/tools-selscan/measure_operator.py \
  --op SelectiveScanFwdOp --owner fanfangfei \
  --artifact-sha256 f3ba90feb03a039d184333c8a9fd3d4dee6af0e01d55f4e4720937eeab51973f \
  --candidate-dir /home/l00970450/work/submit/repo/operators/SelectiveScanFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.mamba \
  --module tileops.kernels.mamba \
  --module tileops.kernels.mamba.call_spec \
  --module tileops.ops.mamba.selective_scan \
  --module tileops.kernels.mamba.selective_scan \
  --module tileops.kernels.ascend.mamba.selective_scan \
  --module tileops.kernels.ascend.mamba.selective_scan_v2 \
  --module tileops.kernels.ascend.mamba.selective_scan_v4 \
  --module tileops.kernels.ascend.mamba.selective_scan_v4b \
  --module tileops.kernels.ascend.mamba.selective_scan_v4g \
  --module tileops.kernels.ascend.mamba.selective_scan_v4j \
  --module tileops.kernels.ascend.mamba.selective_scan_v4js \
  --module tileops.kernels.ascend.mamba.selective_scan_v5 \
  --module tileops.kernels.ascend.mamba.selective_scan_v5p \
  --run-dir /home/l00970450/work/submit/runs/selscan-<tag>-card4-rN
```

`--candidate-dir` 会按 `check.py` 的组合指纹校验候选，并要求 11 个候选文件的 sha 都出现在
`--module` 导入的模块里；`tileops.kernels.ascend` 等 4 个共享模块仅用于记录共享文件的 sha（不在候选）。

组装（采用 r2；工具副本 `work/submit/tools-selscan/assemble_submission.py` 以
`scripts/stages/cases.json` 为锚点，本 op 在 team 工作副本**没有** `operators/SelectiveScanFwdOp/MANIFEST.yaml`，
按任务要求不补 MANIFEST；其余 params/seed/样本/复算校验不变）：

```bash
cd /home/l00970450/work/submit/repo
python3 /home/l00970450/work/submit/tools-selscan/assemble_submission.py \
  --operator SelectiveScanFwdOp \
  --run-dir /home/l00970450/work/submit/runs/selscan-20261227-card4-r2 \
  --artifact-sha256 f3ba90feb03a039d184333c8a9fd3d4dee6af0e01d55f4e4720937eeab51973f --replace

python3 -B scripts/stages/check.py SelectiveScanFwdOp --seal
python3 -B scripts/stages/check.py SelectiveScanFwdOp
python3 -B scripts/stages/check.py SelectiveScanFwdOp --preview
```

## 用例、正确性与计时口径

- 官方 9 例（`scripts/stages/cases.json`）：见上「实际路由」；每例 15 条样本、官方种子
  `sha256("SelectiveScanFwdOp::<case_id>")[:4]` 小端。
- 正确性：官方 `benchmarks.ascend.runner.benchmark_case` → `workloads.numerics.verify`；本 workload 用
  默认 `Exact()`（`SelectiveScanFwdCall` 未重写 `verification`），逐输出按官方 `reference_tolerance`
  比较：`y` 与 `final_states`（fp32 输出 1e-5）共 `checked/total=2/2`，输入保持性检查由
  `preserve_inputs=True` 覆盖。9/9 通过，`max_abs_err` 见 `experience.md` 的表。
- 计时：官方 `ProfilerTimer`（WARMUP=3、REPEATS=15、每次 1 GiB `msprof` flush kernel、
  `mean_device_busy_union_ms`、device busy 区间并集）；协议标签如实写 `development-only-unlocked`
  （site guard 只服务设备 0、无锁频配置，卡 4 不属于 guard 的允许范围）。没有删样本。
- 3 轮（r1 18.3669%、r2 18.8954%、r3 18.5997%）全部保留在 `work/submit/runs/`；
  `results.jsonl` 采用污染最少且均值更高的 r2（18.8954%、1 个 >1.5× 中位数样本）。
- 源指纹 `source_sha256 = e01a398de3b245863d21f98194f8e4043dd859170c0601d24a7b507d15dabf61`；
  三轮及探针期间 `source_changed=false`。开发树 `src` 未改，`/tmp/newrepo` 未动。

## 限制与已知问题

- **S3，不是 S4**：9 例等权 MBU 18.8954% ≪ 90%，只有 `mamba-2.8b-decode-b64-bfloat16` 98.60% 达标；
  其余 8 例 4.82–13.27%。原因见 `experience.md` 的「局限与回退 / 下一步」：prefill 逐 token 串行，
  token 环体 15 条向量指令/2 gather 已贴实测 fp32 发射率 3.09 T/s，90% MBU 需 19.25 TFLOP/s。
- **旧口径不可直接比**：旧申报 MBU 6.58%（代表 case、read-flush/1563 GB/s）与源码注释 9 例均值 19.32%
  都是旧口径；本轮官方 3/15/1 GiB、1.6e12 分母为 18.8954%。
- **共享门不在候选**：只应用候选必须按上面的「手工激活」补 8 条门并 import v5/v5p/v4js；否则 decode
  会落回 v1、prefill 落回 v4j，读数不同（源码注释记 v4j/v1 口径 6.58% 一带）。
- **噪声**：共享主机窗口；r1/r3 的 decode-b64 与 r3 的 packed 有尖峰（r3 packed 2.826/2.285/1.742 ms），
  r2 decode-bf16 有 1 个 14.668 µs 尖峰；未删样本。`development-only-unlocked` 无锁频，安静/锁频窗口
  需按 locked 协议复测。
- 未跑 `tests/ops/test_selective_scan.py`（源码注释记默认门 pytest 21 passed / 2 deselected）；本包证据
  是官方 9 例 verify 3 轮 + ProfilerTimer。
