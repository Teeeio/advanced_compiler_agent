# MLAPagedFwdOp · S3 优化收尾候选（10 个文件）

`candidate_sha256 = af4a9559cebd1c341800351e2965986a8e120bb382355b4b0fcca3f256edd842`

- 目标仓库：`Teeeio/advanced_compiler_agent`（`team` 分支，本工作副本 HEAD `5e65835`）。
- 实现来源：开发树 `TileOPs-ascend950`（HEAD `2362d1e9d7f48407867bd2463b0bbfee3ab2c023` + 未提交工作树）。
  候选 10 个文件与开发树逐个 `sha256` 相同；测量期间开发树 `src/` 未改动（`source_changed=false`）。
- 指标以 `python -B scripts/stages/check.py MLAPagedFwdOp --describe` 为准：**MFU，目标 80%**，6 个官方 case，
  计时协议 3 warmup / 15 repeats / 1 GiB flush，峰值 `mbu=1.6e12`、`mfu=378.4704e12`。旧申报的
  「MBU 目标 90%」是历史口径（旧 `MANIFEST.yaml` / 旧 read-flush 分母），与当前 MFU 口径不可直接比较。
- 旧的 `work/perf/ops/full/06-MLAPagedFwdOp.md` 记录的是 `v5` / `v5fp8` 时代的数据（旧 1575.4 GB/s /
  370.89 TFLOPS 分母、5 repeats）；当前默认链已经是 `v5fp8sk`，本 README 与 `experience.md` 分开标注口径。

## 1. 文件清单（flat）

| 候选文件 | 开发树来源 | sha256 | 状态 |
|---|---|---|---|
| `ops/attention/mla.py` | `src/tileops/ops/attention/mla.py` | `d18f5f9e…` | HEAD 原样；`MLAPagedFwdOp` 前端 |
| `kernels/attention/mla/__init__.py` | `src/tileops/kernels/attention/mla/__init__.py` | `4df5f057…` | HEAD 原样；MLA 前端包初始化 |
| `kernels/attention/mla/decode.py` | `src/tileops/kernels/attention/mla/decode.py` | `0d1b4192…` | HEAD 原样；包初始化会 import |
| `kernels/attention/mla/paged.py` | `src/tileops/kernels/attention/mla/paged.py` | `ba081b34…` | HEAD 原样；`MLAPagedFwdKernel` / `MLAPagedSeesawKernel` |
| `kernels/attention/mla/prefill_varlen.py` | `src/tileops/kernels/attention/mla/prefill_varlen.py` | `d9cb12cc…` | HEAD 原样；包初始化会 import |
| `kernels/attention/mla/prefill_varlen_ws.py` | `src/tileops/kernels/attention/mla/prefill_varlen_ws.py` | `42110f78…` | HEAD 原样；包初始化会 import |
| `kernels/ascend/attention/mla_paged.py` | `.../mla_paged.py` | `40367d69…` | 工作树新增；注册 key `ascend`，`_fused` 分派 + torch 回退 |
| `kernels/ascend/attention/mla_paged_fused.py` | `.../mla_paged_fused.py` | `8e959156…` | 工作树新增；`TILEOPS_MLA_IMPL` 默认 `v5fp8sk` 与分派 |
| `kernels/ascend/attention/mla_paged_v5_fp8.py` | `.../mla_paged_v5_fp8.py` | `8a080b1e…` | 工作树新增；v5fp8（16-bit cache / 核内 fp8 cache 转换） |
| `kernels/ascend/attention/mla_paged_v5_fp8_splitk.py` | `.../mla_paged_v5_fp8_splitk.py` | `cd0233f5…` | 工作树新增；ragged split-KV phase-1 + combine |

**不在 candidate、但默认链会 import 的共享文件**（sha 只记入
`environment.json.implementation_modules`；公共接线由独立 PR 提交）：

| 共享文件 | sha256 | 作用 |
|---|---|---|
| `src/tileops/kernels/ascend/__init__.py` | `7512e4a847cc9558a1af6ea58d42db1a58d1ca8aa1e3ce9ba192bbce807a9885` | 包初始化（含其它算子的门；**没有** MLAPaged 门） |
| `src/tileops/kernels/ascend/attention/__init__.py` | `f75b1c03b8b9547cd65a0ec7bfe0b49d6698a2261e1443ddc477f9a24f037122` | import `mla_paged` 等 Ascend attention kernel |
| `src/tileops/kernels/attention/__init__.py` | `dc5cc80fd1144c77aca4d0ba0a5fe9ea3929824df3c722d64ac73323e454899c` | 导出 MLA 前端 kernel 给 op |
| `src/tileops/kernels/attention/call_spec.py` | `9b68dbdc26e869e1ad5e8dcd3fb762d072e6644f9bf0795d177015b1468837ad` | `MLAPagedCall` / `MLAPagedFwdInterface` 等共享 call spec |
| `src/tileops/kernels/ascend/attention/nsa_common.py` | `857161683483c3dba8bc18db0d9d1f226064d1432778cc01dae3a6951a869424` | `calibrated_cube_blocks()` 等共享 attention 辅助 |

`mla_paged_fused.py` 还会无条件 import `mla_paged_v5_fp8_splitk`，后者 import `mla_paged_v5_fp8`；候选里四个
Ascend 模块是完整闭合的默认加载链。

## 2. 默认门与手工激活

**唯一影响本链的默认门在候选文件内**：`mla_paged_fused.py:555` 的
`os.environ.setdefault("TILEOPS_MLA_IMPL", "v5fp8sk")`。本轮 shell **没有 export 任何 `TILEOPS_MLA_*` /
`MLAV5_*`**；共享 `kernels/ascend/__init__.py` 不为 MLAPaged 设门。

模块内默认值（未设置时）：`TILEOPS_MLA_IMPL=v5fp8sk`、`MLAV5_ORDER=late`、`MLAV5_DSPLIT=1`、
`MLAV5_SLOTS=2`、`MLAV5_ABL=""`（无消融，`_A5` 为空集）、`MLAV5_SVER=2`、`MLAV5_PVER=1`、
`MLAV5_STAGES=2`、`TILEOPS_MLA_SPLITK_FP16P=0`（ragged phase-1 写 fp32 partial）。

**手工激活**（当目标树的共享 `kernels/ascend/__init__.py` 被回退或单应用 candidate 时）：

```bash
export TILEOPS_MLA_IMPL=v5fp8sk       # 可选：mla_paged_fused.py 自己也会 setdefault
python -c "import tileops.ops.attention.mla, \
tileops.kernels.attention.mla, \
tileops.kernels.ascend.attention.mla_paged, \
tileops.kernels.ascend.attention.mla_paged_fused, \
tileops.kernels.ascend.attention.mla_paged_v5_fp8_splitk"
```

`kernels/attention/call_spec.py`（`MLAPagedCall`/`MLAPagedFwdInterface`）、
`kernels/ascend/attention/nsa_common.py`（`calibrated_cube_blocks`）与
`kernels/attention/mla/{decode,prefill_varlen,prefill_varlen_ws}.py` 是 HEAD 原样依赖；只应用候选 overlay 时
必须保证这些文件仍在目标树中。`ops/attention/mla.py` / `kernels/attention/mla/paged.py` 也是 HEAD 原样，
随包列出是为了让默认链可以完整复核。

## 3. 路由（默认 `v5fp8sk`）

- key 只有 1 个：`ascend`（`mla_paged.py` 的 `register_kernel_type("MLAPagedFwdOp", "ascend",
  AscendMLAPagedFwdKernel)`）；被选中的外观类是 `AscendMLAPagedFwdKernel`，内部 `_fused` 由
  `mla_paged_fused.py` 按 `TILEOPS_MLA_IMPL` 解析。
- `v5fp8sk` 下 `AscendMLAPagedFusedKernel = AscendMLAPagedV5Fp8SplitKKernel`；其 `for_call` 只在
  `s_q=1, heads=128, dim=576, dim_v=512, page_size=64, causal, 16-bit cache` 时返回 split 类，否则返回
  `AscendMLAPagedV5Fp8Kernel.for_call(call)`；`forward` 再查 `B=8, W=40, NP=1024` 才走 split-KV + combine。
- 本轮 6 个 case：`ds-v3-ragged-bfloat16-bfloat16`（B=8/W=40/NP=1024）→ split-KV phase-1（32 段 / 28 核 /
  2 步）+ combine；`kimi-k2-fp8-bfloat16-float8_e4m3fn`（fp8 cache，不满足 `cache_dtype in (None, call.dtype)`）
  → v5fp8 的核内 fp8 分支；`ds-v3-4k-bfloat16-bfloat16`、`ds-v3-4k-float16-float16`、
  `ds-v3-32k-bfloat16-bfloat16`、`ds-v3-mtp-bfloat16-bfloat16` → v5fp8 的 16-bit 分支。
- v5fp8 的 16-bit 路径每个 task 处理 1 个 query token × 64 heads（MTE1 数据搬运），1-tile-lag 软件流水
  （`load_score(tile+2)` / `consume_tile(tile+1)`），QK/PV 走 Cube，softmax 走 SimdVF，输出与 row_sum
  写回 fp32/fp16。fp8 分支先用 AIV 把每页 64 行 fp8 转成 bf16/fp16 再进同一 L1/L0 流程；`kv_scale`
  折进 score / out 两个编译期 fp32 常数（不走整池 `kv_cache.to(q.dtype)`）。

## 4. 复现测量

环境（与团队 `env312.md` 一致，只使用卡 4）：

```bash
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0
export ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.2.0
export ASCEND_NPU_ARCH=dav-3510
export PATH="$ASCEND_HOME_PATH/bin:$ASCEND_HOME_PATH/tools/bishengir/bin:$PATH"
export TILELANG_CACHE_DIR=/home/l00970450/work/cache/tilelang-950pr
export PYTHONPATH="$PWD/src:$PWD"                 # 在 TileOPs-ascend950 根目录
export ASCEND_RT_VISIBLE_DEVICES=4                # 只用卡 4
```

```bash
cd /home/l00970450/advanced-compiler/team/fanfangfei/TileOPs-ascend950
python /home/l00970450/work/submit/tools-mlapaged/measure_operator.py \
  --op MLAPagedFwdOp --owner fanfangfei \
  --artifact-sha256 af4a9559cebd1c341800351e2965986a8e120bb382355b4b0fcca3f256edd842 \
  --candidate-dir /home/l00970450/work/submit/repo/operators/MLAPagedFwdOp/submission/candidate \
  --module tileops.kernels.ascend \
  --module tileops.kernels.ascend.attention \
  --module tileops.kernels.attention \
  --module tileops.kernels.attention.call_spec \
  --module tileops.kernels.ascend.attention.nsa_common \
  --module tileops.ops.attention.mla \
  --module tileops.kernels.attention.mla \
  --module tileops.kernels.attention.mla.decode \
  --module tileops.kernels.attention.mla.paged \
  --module tileops.kernels.attention.mla.prefill_varlen \
  --module tileops.kernels.attention.mla.prefill_varlen_ws \
  --module tileops.kernels.ascend.attention.mla_paged \
  --module tileops.kernels.ascend.attention.mla_paged_fused \
  --module tileops.kernels.ascend.attention.mla_paged_v5_fp8 \
  --module tileops.kernels.ascend.attention.mla_paged_v5_fp8_splitk \
  --run-dir /home/l00970450/work/submit/runs/mlapaged-<tag>-card4-rN
```

驱动器只复用官方核心：`benchmarks.ascend.runner.benchmark_case`（官方 seed/workload 输入 +
`workloads.numerics.verify`）与官方 `benchmarks.ascend.timing.ProfilerTimer`（3/15/1 GiB）。站点 guard 只认
设备 0 且本机没有锁频配置，所以 protocol 如实写 `development-only-unlocked`，没有冒用 locked 协议。
组装与自检（在共享工作副本仓库根）：

```bash
python3 /home/l00970450/work/submit/tools-mlapaged/assemble_submission.py \
  --operator MLAPagedFwdOp --run-dir <采用轮> \
  --artifact-sha256 af4a9559cebd1c341800351e2965986a8e120bb382355b4b0fcca3f256edd842 --replace
python3 -B scripts/stages/check.py MLAPagedFwdOp --seal
python3 -B scripts/stages/check.py MLAPagedFwdOp
python3 -B scripts/stages/check.py MLAPagedFwdOp --preview
```

## 5. 用例、正确性与计时口径

- 官方 6 个 case、`MLAPagedWorkload`：输入 `q`（`(B,S_q,H,DK)`，fp16/bf16）、`kv_cache`
  （`(NP,PS,DK)`，同 dtype 或 `float8_e4m3fn`）、`block_table`（int32）、`cache_seqlens`（int32）、
  `kv_scale`（仅 fp8，`0.5`）；输出 `o`、`lse`（2 个输出，参考是每请求 gather 后 fp32 注意力）。
- 官方 `workloads.attention.mla.MLAPagedWorkload.verification` 的容差原样使用：`o` 用
  `atol=rtol=eps` + normalized squared error `<= eps^2/10`，`lse` 用 `atol=2e-4, rtol=1e-6`；
  `checked_outputs = total_outputs = 2`（o、lse），不改容差。种子为
  `sha256("MLAPagedFwdOp::<case_id>")` 前 4 字节小端。
- 计时：官方 ProfilerTimer，per-sample `mean_device_busy_union_ms`，每例 15 个样本（预 3），1 GiB flush；
  `samples_ms` 与 `records[].latency_ms` 一一相等；`results.jsonl` 不删任何样本。
- `mfu_pct = flops*1e5/(latency_ms*378.4704e12)`，目标 80%；`mbu_pct` 同时按 `declared_bytes*1e5/(latency*1.6e12)`
  给出（仅参考，不是本算子判定指标）。

## 6. FP8 参考的本地 workaround（只改测量驱动）

本机 torch_npu 对 `float8_e4m3fn` 的 `aclnnIndex` / `aclnnIsClose` 不支持（错误码 161002）：

1. `workloads/attention/mla.py::MLAPagedWorkload.ref_program` 的每请求 `kv_cache[pages]` 走 aclnnIndex，
   报 `Tensor self not implemented for DT_FLOAT8_E4M3FN`；
2. `workloads/numerics.py::_unchanged` 的输入保持检查用 `torch.testing.assert_close`（aclnnIsClose）比较
   fp8 cache，同样不支持。

`tools-mlapaged/measure_operator.py` 只对 `MLAPagedFwdOp` 的 FP8 分支做两条数值等价桩：索引用
`kv_cache.view(torch.uint8)[pages].view(torch.float8_e4m3fn)`（同一批字节，取回后再 `.float()`），输入保持用
uint8 位视图的 `torch.equal`；**容差、参考数学、16-bit 路径均未改动**，开发树与共享文件未改。公开仓库的
PR #51 是给 `PagedKVCacheGatherFwdOp` 的同类修复，不覆盖本 workload；在共享 tree 补上等价 FP8 分支之前，
正式 runner 在同一 venv 跑 `kimi-k2-fp8-bfloat16-float8_e4m3fn` 仍会复现这两处报错（与 Paged/MLAKV 同一类
环境限制，已在 `environment.json.correctness_note` 与 `experience.md` 披露）。

## 7. 局限、回退与未入候选的实验

- **回退/消融**：`TILEOPS_MLA_IMPL=v5fp8` 去掉 ragged split-KV（回到 v5fp8；旧口径 ragged 约 13%，
  本协议未重测）；`TILEOPS_MLA_IMPL=v5` 走 `mla_paged_v5.py`（**不在候选**，需要目标树保留原文件）；
  `v5fp8sk` 的非 ragged 调用同样回落到 v5fp8。`TILEOPS_MLA_SPLITK_FP16P=1` 是实验性的 fp16 partial
  分支，默认 0，未测、未入判定。
- **ragged 的 split-KV 不是 bit-exact**：PV / row_sum 的 fp32 累加树从「按 tile 顺序加」变成「段内相加
  再合并」，与 v5fp8 的差异为 o `max_abs 4.88e-4`、lse `9.54e-7`（12-21 用户已批准容差类改动，官方
  workload 容差内通过）。其余 5 例仍走未改动的 v5fp8 路径。
- **未入候选的负结果**（详见 `experience.md`）：`mla_paged_v5_w.py`（row_sum 8 行打包 +15.7%）、
  `mla_paged_v5_qk.py`（QK 独占 stage，schema1/2 不可行、schema3 +19.6%）、`mla_paged_v5_ring.py`
  （`_SLOTS=1` + 编译器版本 2，6/6 逐位 DIFF、+36.7%）、`mla_paged_v8/v9.py`（5/6 槽环；v9 六相展开
  撞 flag-id 预算）、`mla_paged_v5.py`（v5 旧路径，默认已被 v5fp8 取代）等。默认链只加载上面 10 个文件。
- **共享 `kernels/ascend/__init__.py` 不含 MLAPaged 门**：默认行为完全由候选内 `mla_paged_fused.py`
  的 `setdefault` 决定；该文件是 op 专属文件，直接随候选提交。
