# MoEGroupedGemmFP8FwdOp · OpenTileIR/Triton 提交候选（S3，2026-12-31）

**状态：官方 14/14 verify 通过，官方 3/15 + 1 GiB flush + device-busy union 协议测得 14/14；14 例等权平均 MBU 84.48%（基线 0.47%，约 181×）；目标 90% 未达，按 S3 `optimization` 提交。**

## 文件与指纹

| 文件 | 说明 |
|---|---|
| `candidate/fp8.py` | 实现：Triton `@triton.jit` kernel 族 + `moe_grouped_gemm_fp8(a, a_scale, b, b_scale, layout_metadata, out=None)`（`moe` 为同函数别名） |
| `candidate/opentile_runner.py` | 官方 runner 适配器：`factory(op_name, case)` 返回 `{"opentile": Implementation(run)}`；`run(*inputs)` 输入顺序 `a, a_scale, b, b_scale, layout_metadata` |
| `candidate/README.md` | 本说明（不参与 `candidate_sha256`） |

`candidate_sha256` 与 `results_sha256` 以 `submission.json`（`--seal` 生成）为准。

## 路线与环境

- 路线：`OpenTileIR`（Triton DSL + OpenTile 编译器栈：Triton 3.6.0 `triton_opentile` / `triton.backends.opentile` + OpenTileConverter + OpenTileAS @ `ab1595f954` + OpenTileIR；编译目标 `opentile_ascend / Ascend950PR_9579`）。
- 环境：Ascend950PR_9579（28 cube / 56 vector）、CANN 9.2.0、Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15。
- 官方用例：`scripts/stages/cases.json::MoEGroupedGemmFP8FwdOp` 全部 14 例（12 decode + 2 e8 prefill），无缩减。

## 实现要点

1. **原生 FP8 Cube**：`tl.dot(a_fp8, tl.trans(b_fp8))` 直接走 950PR FP8 矩阵乘（OpenTileAS 的 `mmaf` 路径），去掉基线对整张 `a`/`b` 的 fp16 软件解包（2 次额外 launch + 物化）。
2. **按 block scale 累加**：K 每 128 元素块分别乘 `a_scale` 行块与 `b_scale` 列块，保持与参考 `a*scale @ b*scale` 的块缩放语义；`a_scale` 预转置为 `[E, K//128, M]` 连续读（e8 路径）。
3. **masked 布局稀疏性**：核内读 `layout_metadata[g]`（每 expert 有效行数）并 clamp 到 M，`if count > 0` 跳过空 expert；只按有效行写输出。
4. **持久 28 核调度**：`grid=(28,)` + `task_id` 步进；e8 分支用均衡映射（max/avg 1.034）与 `BN=256`；decode 分支按 shape 静态分派（`_moe_fp8_decode_bk` / `_moe_fp8_decode_dual128` / `_moe_fp8_decode_bn512b` / `_moe_fp8_decode_bn512k_dynbm` / `_moe_fp8_e8_adaptive`），`multibuffer=False` 用于双 b 块/双 acc 结构，`True` 用于单 dot 结构。
5. **安全回退**：`M`/`N`/`K` 非对齐或 `M` 不为 16 倍数时走原 masked `_unpack` + `_expert`（32×32）回退路径，保证任意 shape 数值正确。

## 如何加载与复现

- 候选加载：把 `candidate/` 加入 `PYTHONPATH`，调用 `opentile_runner.factory("MoEGroupedGemmFP8FwdOp", case)`，或直接 `from fp8 import moe_grouped_gemm_fp8`。
- 官方 runner（参考，正式计时需站点锁频配置）：
  ```bash
  PYTHONPATH=<candidate_dir> python scripts/benchmark_ascend.py \
      --run-dir <new_run_dir> --op MoEGroupedGemmFP8FwdOp \
      --implementation-factory opentile_runner:factory --clock-config <clock.json>
  ```
- 本提交的逐例记录由同一实现（本 candidate 文件）在 950PR 上按官方协议复测：预热 3 次、15 次独立 profiler 采样（每次前 1 GiB cache flush）、`mean_device_busy_union_ms`，并逐例用 `workloads.numerics.verify`（`case.verification`）校验全部输出。
- 平台必要环境：OpenTile 工具链需加载（激活站点脚本后 `opentileas` / `tile-opt` / `tile-translate` / `open-tile-ir-opt` 与带 opentile 后端的 Triton 可用）。NPU 设备需独占/加锁（本机 `/run/lock/ascend-npu/device-0.lock`）。

## 用例范围与结果（官方 3/15 + 1 GiB flush 口径）

| case_id | 形状 (E,M,N,K) | latency (µs) | MBU % | MFU % |
|---|---|---:|---:|---:|
| ds-v3-e8-up-masked | 8,128,4096,7168 | 237.51 | 64.97 | 50.17 |
| ds-v3-e8-down-masked | 8,128,7168,2048 | 112.13 | 72.52 | 53.13 |
| ds-v3-dec-b64-up | 32,64,4096,7168 | 543.20 | 94.73 | 1.83 |
| ds-v3-dec-b64-down | 32,64,7168,2048 | 287.32 | 89.66 | 1.73 |
| ds-v3-dec-b256-up | 32,256,4096,7168 | 680.20 | 86.72 | 5.84 |
| ds-v3-dec-b256-down | 32,256,7168,2048 | 343.74 | 86.20 | 5.78 |
| qwen3-235b-dec-b64-up | 16,64,3072,4096 | 145.71 | 86.66 | 2.92 |
| qwen3-235b-dec-b64-down | 16,64,4096,1536 | 77.44 | 81.77 | 2.75 |
| qwen3-235b-dec-b256-up | 16,256,3072,4096 | 156.10 | 81.69 | 10.90 |
| qwen3-235b-dec-b256-down | 16,256,4096,1536 | 86.25 | 74.77 | 9.87 |
| kimi-k2-dec-b64-up | 48,64,4096,7168 | 717.10 | 89.67 | 1.38 |
| kimi-k2-dec-b64-down | 48,64,7168,2048 | 358.05 | 89.89 | 1.39 |
| kimi-k2-dec-b256-up | 48,256,4096,7168 | 951.01 | 92.90 | 4.18 |
| kimi-k2-dec-b256-down | 48,256,7168,2048 | 489.12 | 90.60 | 4.06 |

**平均 MBU = 84.48%（目标 90%，差 5.52pp）；14/14 verify 通过**；逐例 15 个采样见 `results.jsonl`。

## 已知限制

- `e8-up/down` 仍受 `aic_mte2`（实测 91–97%）与 `a` 跨 n-tile 重读（11×/21×）限制；尝试的 `BN=512`、`BK=256/512 extract_slice` 被 OpenTileAS PlanMemory `UB 253,952 B`（extract 峰值 5.1e5–8.4e5）挡住，`permute(0,2,1)` 不支持，`eviction_policy` / `l2_bypass` 属性未落到 OpenTileIR。
- `qwen3-235b-dec-b256-down`（74.77%）受 K=1536 短流水、128 任务 4.57 波尾波、128B 行段 MTE2（~50 GB/s/core）限制；`bn512k_dynbm` 的 `count≤16` 分支实际仍是 BK=128（此前日志笔误），本轮未改 BK。
- 无效行 `[count, M)` 写入非零/未初始化值（沿用官方 verify 的 valid-rows 口径；绝不越界/跨组），非对齐 shape 走安全回退。
- 更多负结果与后端限制见本地调优日志（`opt_log.md`，未随提交包提交）。
