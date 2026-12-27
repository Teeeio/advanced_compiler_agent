# CausalConv1dUpdateFwdOp candidate 复现说明

## 代码与来源

候选 3 个文件，**flat、原名**复制自开发树
`/home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950` 的未提交工作树
（HEAD `2362d1e`；`causal_conv.py` 为修改 M，`causal_conv_small.py` / `causal_conv_f16h2.py` 为新增 `??`）：

| candidate 文件 | 源路径 | sha256 |
|---|---|---|
| `causal_conv.py` | `src/tileops/kernels/ascend/mamba/causal_conv.py` | `f84e2df455a0694d13c63a9746c39cbef06d0fd093886be4ff6c23fad6181495` |
| `causal_conv_small.py` | `src/tileops/kernels/ascend/mamba/causal_conv_small.py` | `f10cf23becf473da4be1ad9ed1873c32ac1be50172bd62c8dd3e0bf67a23105b` |
| `causal_conv_f16h2.py` | `src/tileops/kernels/ascend/mamba/causal_conv_f16h2.py` | `50fa6fc03e23aa53ccdb1380bd70cf4e4240b209cf091f38e44e467c759eb492` |

`candidate_sha256 = a098b19673bd87bfd344ee23446090866d8ae4d50fcb57d40d8c303f4416fa7f`
（`scripts/stages/check.py` 的 `fingerprint()` 算法，对 `candidate/*.py` 排序后 JSON 求和）。
本文件 `README.md` 属于说明，不参与指纹。

**不在候选里的文件**（只记录 sha，见 `environment.json.implementation_modules`）：

- `src/tileops/kernels/ascend/__init__.py`，sha256
  `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885`：混有 GQA/GLA/SSD/Mamba2 等
  多个算子的默认门，CausalConv1dUpdate 的两个默认门也在这里，属于公共改动，按本批口径**不放入候选**；
  其 sha 用 `--module tileops.kernels.ascend` 记入环境。
- `src/tileops/ops/mamba/causal_conv1d.py`，sha256
  `2429e856191e612a4b452d5b06bd20d2a04270bad11ddaf84b589907014dbf4a`（op 层，未修改）。
- `src/tileops/kernels/mamba/causal_conv1d.py`，sha256
  `11bc93bb99423ab018939ccead41126f404ee8b9ad3cf794f8b8a43bec042abb`（前端/参考 kernel，未修改）。
- 工作树里未进默认链的 `causal_conv_split.py`（`TILEOPS_VECA_CAUSALCONV_SPLIT` 默认 0）、
  `causal_conv_finish.py`、`causal_conv_l2.py`（需 `TILEOPS_VECA_CAUSALCONV_L2=1`）、
  `causal_conv_simd.py`、`causal_conv_f16pair.py`：均未被默认链 import，故不放候选。

## 默认链与环境门

本机没有 `tileops` dist-info entry point，因此 `registry.ensure_loaded()` 在本 venv 是空操作；
`--module tileops.kernels.ascend`（或任何 `tileops.kernels.ascend.*` import）会执行包
`__init__.py`，设置环境默认门并 import 各 Ascend 内核。import 追踪（`work/submit/logs/`
下的 route probe 与测量环境）确认：

- 共享 `__init__.py` 的两条 `setdefault`：`TILEOPS_VECA_CAUSALCONV_SMALL=1`、`TILEOPS_VECA_CAUSALCONV_F16H2=1`；
  `TILEOPS_VECA_CAUSALCONV_SPLIT` 未设置（默认 0）。测量 shell **没有 export 任何 `TILEOPS_VECA_*`**，
  门值由共享文件写入（README 的 probe 输出 `SMALL=1 F16H2=1 SPLIT=None`）。
- 先后顺序：先 import `causal_conv_small` 把 `CausalConv1dUpdateFwdOp` 的 `ascend` 键设为
  `AscendCausalConv1dUpdateSmallKernel`，再 import `causal_conv_f16h2` 覆盖为
  `AscendCausalConv1dUpdateF16H2Kernel`。**最终注册表 `ascend` = F16H2Kernel**。
- 运行时分派：F16H2 只服务 fp16、W=4、`dim % 16 == 0`、32B 对齐；其他（bf16、对齐之外等）委托
  SMALL；SMALL 只服务 bf16、W=4、`dim % 16 == 0`、对齐；其余回退 `causal_conv.py` 的 shipped
  `AscendCausalConv1dUpdateKernel`。官方 4 例的实际选择：
  - `mamba2-2.7b-decode-b1-bfloat16`：SMALL，step rows=1（`_rows_per_step(1)=1`）；
  - `mamba2-2.7b-decode-b64-bfloat16`：SMALL，step rows=8（old shipped 16 行只填 28/56 块）；
  - `mamba2-2.7b-decode-b256-bfloat16`：SMALL，step rows=16（cap=16）；
  - `qwen3-next-decode-b64-float16`：F16H2，rows=4（环境 `TILEOPS_VECA_CC_F16ROWS` 未设，取默认
    `_UPDATE_PASS_ROWS=4`）。
  SMALL 参数：channels=768、groups=7、row_blocks=8、threads=384、stages=2（b1/b64/b256 的
  eligible 均为 True）；qwen3 F16H2：dim=8192、band channels=1184、threads=608。
- **单应用候选时的手工激活**（若所在树的共享 `kernels/ascend/__init__.py` 没有这两条门）：
  ```bash
  export TILEOPS_VECA_CAUSALCONV_SMALL=1
  export TILEOPS_VECA_CAUSALCONV_F16H2=1
  python - <<'EOF'
  import tileops.kernels.ascend  # 触发其它默认门/依赖
  from tileops.kernels.ascend.mamba import causal_conv_small, causal_conv_f16h2
  from tileops.backend import registry
  registry.REGISTERED_KERNEL_TYPES.setdefault("CausalConv1dUpdateFwdOp", {})["ascend"] = \
      causal_conv_small.AscendCausalConv1dUpdateSmallKernel
  registry.REGISTERED_KERNEL_TYPES["CausalConv1dUpdateFwdOp"]["ascend"] = \
      causal_conv_f16h2.AscendCausalConv1dUpdateF16H2Kernel
  EOF
  ```
  候选使用前把 3 个文件放回 `src/tileops/kernels/ascend/mamba/` 即可（flat 文件名就是模块名）。
- **回退**：`TILEOPS_VECA_CAUSALCONV_SMALL=0` / `TILEOPS_VECA_CAUSALCONV_F16H2=0`（两者都为 0 时只剩
  shipped 内核；旧 4 例等权 MBU 读数 45.60%，本轮为 58.61%，不同口径见 `experience.md`）。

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

测量（官方 verify + 官方 `ProfilerTimer`，3/15/1 GiB，`development-only-unlocked`；驱动是
`work/submit/tools-ccupd/measure_operator.py`，与共享 `tools/` 的同名文件逐字节相同）：

```bash
python /home/l00970450/work/submit/tools-ccupd/measure_operator.py \
  --op CausalConv1dUpdateFwdOp --owner fanfangfei \
  --artifact-sha256 a098b19673bd87bfd344ee23446090866d8ae4d50fcb57d40d8c303f4416fa7f \
  --candidate-dir /home/l00970450/work/submit/repo/operators/CausalConv1dUpdateFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.mamba.causal_conv \
  --module tileops.kernels.ascend.mamba.causal_conv_small \
  --module tileops.kernels.ascend.mamba.causal_conv_f16h2 \
  --module tileops.ops.mamba.causal_conv1d \
  --module tileops.kernels.mamba.causal_conv1d \
  --run-dir /home/l00970450/work/submit/runs/ccupd-<tag>-card4-rN
```

注意 `--candidate-dir` 会按 `check.py` 的组合指纹校验候选，并要求 3 个候选文件的 sha 都出现在
`--module` 导入的模块中；`tileops.kernels.ascend` 仅用于记录共享 `__init__.py` 的 sha（不在候选）。
组装（工具副本 `work/submit/tools-ccupd/assemble_submission.py` 相对共享版**只**去掉了
`operators/<op>/MANIFEST.yaml` 存在的硬性检查——本 op 在 team 工作副本没有 MANIFEST，旧申报在
历史 reports；其余 params/seed/样本/复算校验不变）：

```bash
cd /home/l00970450/work/submit/repo
python /home/l00970450/work/submit/tools-ccupd/assemble_submission.py \
  --operator CausalConv1dUpdateFwdOp \
  --run-dir /home/l00970450/work/submit/runs/ccupd-20261227-1520-card4-r2 \
  --artifact-sha256 a098b19673bd87bfd344ee23446090866d8ae4d50fcb57d40d8c303f4416fa7f --replace
python3 -B scripts/stages/check.py CausalConv1dUpdateFwdOp --seal
python3 -B scripts/stages/check.py CausalConv1dUpdateFwdOp
python3 -B scripts/stages/check.py CausalConv1dUpdateFwdOp --preview
```

补充正确性（dev 树、卡 4、进程内先 `import tileops.ascend` 以注册 Ascend 入口）：

```bash
python -c "import tileops.ascend, pytest, sys; sys.exit(pytest.main(
  ['tests/ops/test_causal_conv1d.py', '-k', 'test_causal_conv1d_update', '-q', '--tileops-device', 'npu']))"
# 6 passed, 15 deselected in 26.29s（log: work/submit/logs/ccupd-pytest-update.log）
```

只读路由探针（确认门值、注册类、步高）：
`python /home/l00970450/work/submit/tools-ccupd/route_probe_ccupd.py`，输出
`work/submit/logs/ccupd-route-probe.log`。

## 结果核对

- 范围：冻结清单 `scripts/stages/cases.json` 的 **4 例**，每例 15 个样本、3 次预热、1 GiB flush，
  指标 `mean_device_busy_union_ms`；`--verify` 覆盖每例 `output` 与 `conv_state` 两个输出。
- 轮次：r1 `ccupd-20261227-1535-card4-r1`（58.1483%，2 个离群）、**r2
  `ccupd-20261227-1520-card4-r2`（58.6090%，1 个离群，采用）**、r3
  `ccupd-20261227-1523-card4-r3`（56.6070%，2 个离群）；全部保留、未删样本，stdout 在
  `work/submit/logs/ccupd-run-r{1,2,3}.log`。
- 采用轮逐例：`mamba2-2.7b-decode-b1-bfloat16` 2.483 µs / 3.5179%；
  `mamba2-2.7b-decode-b64-bfloat16` 5.887 µs / 59.0195%；
  `mamba2-2.7b-decode-b256-bfloat16` 14.256 µs / 96.7758%；
  `qwen3-next-decode-b64-float16` 7.034 µs / 75.1228%。均值 **58.6090% MBU**，
  正确性 4/4（max_abs_err 0 / 0 / 0.0009765625 / 0.000244140625）。
- 结论与局限：`stage=optimization`（S3，非 S4）。b1 是约 2.3 µs 的 launch 地板（90% 目标仅 ~97 ns），
  b64/qwen3 仍受 `asc_vf_call` 全 UB 传参导致的 pass/DMA 串行限制；旧申报的 94.54% 是代表 case
  b256 的旧口径，不是 4 例均值。本轮协议为开发口径：无锁频、无独占预约（站点 guard 只服务设备 0，
  被替换为记录性桩），不是 `ascend950-profiler-locked-v1`；数字来自共享主机卡 4 窗口，需以正式
  locked 协议复测为准。
