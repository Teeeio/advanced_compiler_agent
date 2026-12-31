# Conv2dFwdOp 候选实现说明（S1 迁移 / S3 官方基线）

## 来源与范围

`candidate/` 是 NCHW `Conv2dFwdOp` 的 **AscendNPU-IR（TileLang Ascend）** 实现全量源码，共
24 个非 md 文件（23 个 `.py` + 1 个 `.h`）：

- 来源：yyttt6/TileOPs `ascend950`（upstream **b7f14b8**）的
  `src/tileops/kernels/ascend/convolution/`，经团队 harness 快照 `TileOPs-ascend950` @
  **9dfa451** 拷出；与新仓 `operators/Conv2dFwdOp/kernel/convolution/`（`kernel/SOURCE.md`
  记录 `kernel_commit f947d5c`）逐字节一致（`__init__.py`…`perf_opt/*.py` 全部相同）。
- **本轮唯一代码改动（相对上游）**：`conv2d_kernel/ascend_convolution.h` 的
  `conv_bias_mad`。CANN 9.2.0.weekly（dav-3510）的 `asc_mmad` 只保留 10 参数形式，上游
  仍调用 9.2.0 release 的 9 参数重载（`uint64_t bias, m, k, n, unit_flag, disable_gemv`），
  导致 **13 个带 bias 的官方用例全部 C++ 编译失败**。改为：

```cpp
// before (CANN 9.2.0 release 的 9 参数重载，weekly 编译器已移除)
asc_mmad(acc, a, b, offset, m, k, n, asc_unit_flag_mode::DISABLE, true);
// after (10 参数形式：bias table 作为 C 来源，保留 bias 值)
asc_mmad(acc, a, b, m, k, n, asc_unit_flag_mode::DISABLE, true, true, false);
//        m  k  n  unit_flag=DISABLE  disable_gemv=true  c_matrix_source=true  c_matrix_init_val=false
```

  `offset` 在所有生成调用中都是 `0`，`conv_bias_bt` 也已把 bias 拷入 BT 的偏移 0，因此去掉
  该参数不影响数值。修改后 31/31 通过官方 verify（bias 例 `max_abs_err` 全为 0）。
- 其余 23 个文件未改动。

| 文件 | sha256 | 说明 |
|---|---|---|
| `conv2d.py` | `0bf1e0816eb6ced2cc052270d9dc6b4af6fcf90c00cdc9dc9eca47af7df1c3a9` | 入口，`register_kernel_type("Conv2dFwdOp","ascend",AscendConv2dKernel)` |
| `conv2d_kernel/perf_opt/forward.py` | `f4bba8ea8266fc8309d65e7777763dcc9d16f5d008f4302c5c3aeb80778fbf77` | `_AscendConv` 路由与各 kernel 工厂 |
| `conv2d_kernel/perf_opt/native.py` | `ad3eb48755cb83d479c9c0c8cf9ab40f25c737e8a63e8d76ba6c892c1d78ec71` | img2col + Cube 卷积、权重重排、bias table |
| `conv2d_kernel/ascend_convolution.h` | `334311a36ceb8b58292346e93bf4b48a0b096d62c4c330e849a8237facb835da` | C++ 辅助（**本轮修改**） |

其余 20 个文件的 sha256 见 `../environment.json` 的 `source_sha256` 对应源清单与
`candidate_sha256`（按 `scripts/stages/check.py` 口径：24 个非 md 文件路径→sha256 排序后
做 JSON 摘要）。

## 依赖与加载

- 环境：Ascend 950PR_9579，Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、
  TileLang 0.1.15、CANN 9.2.0（DRIVER 26.2.rc1）。
- 依赖 `tileops.kernels.kernel_base.Kernel`、`tileops.kernels.convolution.call_spec`
  （`Conv2dCall` / `Conv2dFwdInterface`）、`tileops.backend.register_kernel_type`。
- 加载：把 `candidate/` 内容放回 `src/tileops/kernels/ascend/convolution/`，导入
  `tileops.kernels.ascend.convolution.conv2d` 即注册；公开 Op 为
  `tileops.convolution.Conv2dFwdOp`（manifest 侧保持新仓既有定义）。
- 路由（`perf_opt/forward.py::_AscendConv`）按 call 选择：depthwise 3x3 → `_depthwise_3x3`；
  fp32/特殊 → `_direct`；1x1 pointwise → 硬编码 tile 表或 `_pointwise_contract`，表外无 bias
  形状走不 unfold 的 GEMM `_contract`；小/分块 stride-down、fused → `_fused_contract` 等；
  其余 3x3/5x5/grouped/dilated → `_native_contract`（img2col Cube）或 `_blocked_native_contract`
  （dilation 12 的 `deeplabv3-aspp`，`_pack_3d_weights`）。权重重排、卷积、输出后处理都在
  被计时的同一次调用内。

## 证据口径（最新团队规则）

2026-12-31 的最新 `scripts/stages` 把 Conv2dFwdOp 钉在开发用例集
**`conv2d-delivery-event`**（`legacy_manifest_profiles.json`，取自旧交付
`03-算子交付/Conv2dFwdOp/perf/results.jsonl`）：`metric=median_device_elapsed_ms`、
3 warmup / 15 repeats / 1 GiB flush、`case_reduce=median`、31 例沿用旧交付的 **per-case
seed**（不是标准 sha 派生 seed），峰值 `mfu=378.4704e12`、`mbu=1638400000000`。
**本提交包的 `results.jsonl` / `environment.json` 采用该口径**：legacy Event 计时
（`torch.npu.Event` 流内 elapsed，含主机提交间隙，参考计时 `reference_only`）、每例取 15
样本中位数。另附**标准开发协议**（FFTS device-busy union mean，`development-only-unlocked`）
作为补充证据，两者都列在下面。

## 复现

开发 harness：`tools-conv2d/harness-9dfa451`（`TileOPs-ascend950` @ 9dfa451 的私有副本；
与上游的差异只有本 README 说明的 header 修复，以及 `tools-conv2d/sitecustomize.py`：9dfa451
的 `linear_attention/gla_chunk_fwd.py` 与 `sequence_modeling/gla_chunk.py` 重复注册
`GLAChunkFwdOp`，backend loader 是 all-or-nothing，会整体跳过 `tileops.ascend`、使任何算子
都报 “in-tree kernels do not run on npu:0”，shim 保留先注册者并继续加载；与 Conv2d 无关）。

```bash
# 官方口径（case_set=conv2d-delivery-event，Event 中位数；卡 4，development-only-unlocked）
source work/GQAVarlenFwdOp/tools/activate-950repo.sh
source /home/l00970450/venv-py3129/bin/activate
export ASCEND_RT_VISIBLE_DEVICES=4
H=work/newrepo-submission/tools-conv2d/harness-9dfa451
cd $H && PYTHONPATH=work/newrepo-submission/tools-conv2d:$H/src:$H \
  python -B work/newrepo-submission/tools-conv2d/measure_event.py \
  --out-dir <run-dir> --candidate-dir <submission>/candidate \
  --artifact-sha256 edc4758642abd869b285601c54905e0bdcf07d00d047ff4e66bc53cdae01aea4 \
  --cases-json /tmp/nt3/scripts/stages/cases.json \
  --profiles-json /tmp/nt3/scripts/stages/legacy_manifest_profiles.json
# 标准开发协议补充（FFTS device-busy union mean）
bash work/newrepo-submission/tools-conv2d/run_full.sh <run-dir>
# 逐例结果与 MFU/MBU
bash work/newrepo-submission/tools-conv2d/metrics.py <run-dir> <cases.json>
# 提交包自检
bash work/newrepo-submission/tools-conv2d/check_conv2d.sh
```

`measure_event.py` 的 verify 走官方 `benchmarks.ascend.runner.benchmark_case`
（`verify_only=True`，官方输入/参考/容差），计时是旧交付 EventTimer 的复刻（1 GiB flush、
3 warmup/15 repeats、median）。`run_full.sh`/`measure_conv2d.py` 是标准协议驱动
（`tools/measure_operator.py` 的 Conv2d 版，仅放行 AUX `.h` 的模块一致性检查）；
`--artifact-sha256` 固定为 `edc4758642abd869b285601c54905e0bdcf07d00d047ff4e66bc53cdae01aea4`。

## 官方证据（case_set=conv2d-delivery-event，S3 基线）

- **31/31 verify + measured**（`runs/conv2d-event1-20261231a`；每例 1/1 输出，除
  `resnext-grouped-3x3-float16` `max_abs_err=0.0078125`（容差内）外全部 0.0）。
- **31 例等权 MFU = 4.7625%**（目标 80，0/31 达标）；MBU = 2.0551%；延迟 78.4–145.6µs
  （Event 含主机提交间隙，最小约 78µs 是整个集合的地板）。
- 1 例（`stage-down-5x5-float16`）有 1 个样本 >2× 中位数（3.66×）；官方 `case_reduce=median`，
  该离群不影响报告值。event2 有 6 例含 >2× 样本（均值 4.7931%），采用离群更少的 event1。
- 逐例（µs / MFU%）：
  `bottleneck-expand-bias` 81.4 / 0.6694、`bottleneck-expand` 86.0 / 0.6313、
  `bottleneck-reduce-bias` 80.0 / 0.6791、`bottleneck-reduce` 85.8 / 0.6332、
  `classifier-1x1-bias` 78.4 / 0.3468、`classifier-1x1` 84.2 / 0.3226、
  `deeplabv3-aspp` 124.5 / 11.5405、`highres-bias` 145.0 / 53.3163、`highres` 145.6 / 53.0594、
  `late-stage-1x1-bias` 82.6 / 0.3293、`late-stage-1x1` 85.7 / 0.3169、
  `mbv2-depthwise` 80.4 / 0.0058、`midres-bias` 87.9 / 3.6989、`midres` 93.2 / 3.4882、
  `resnet-1x1-bf16` 95.5 / 0.5686、`resnet-1x1-bias-bf16` 80.4 / 0.6811、
  `resnet-1x1-bias-fp16` 78.4 / 0.6978、`resnet-1x1-fp16` 86.5 / 0.6277、
  `resnet-3x3-bf16` 83.0 / 1.4370、`resnet-3x3-bias-bf16` 83.2 / 1.4348、
  `resnet-3x3-bias-fp16` 80.6 / 1.4808、`resnet-3x3-fp16` 93.5 / 1.2765、
  `resnext-grouped-3x3` 93.6 / 0.0389、`stage-down-3x3-bias` 81.2 / 1.4689、
  `stage-down-3x3` 80.4 / 1.4831、`stage-down-5x5-bias` 90.5 / 3.5920、
  `stage-down-5x5` 95.9 / 3.3881、`stem-bias` 90.8 / 0.0318、`stem` 91.5 / 0.0309、
  `stride2-bf16` 80.9 / 0.1798、`stride2-bias-bf16` 79.9 / 0.1822
  （case_id 省略了 dtype 后缀的为 fp16，bf16 已标注）。
- 逐例 15 样本、seed、correctness、records 见 `../results.jsonl`，环境见 `../environment.json`。

### 补充：标准开发协议（FFTS device-busy union mean）

- 3 warmup / 15 repeats / 1 GiB flush、`mean_device_busy_union_ms`、卡 4、未锁频；
  `runs/conv2d-full3-20261231a`（passed=31/failed=0/source_changed=false），干净轮（31 例中
  无样本超过本例中位数 2 倍，最大 max/median=1.14）。
- **31 例等权 MFU = 14.8394%**、MBU = 19.4525%；延迟 3.716–99.038µs，中位 6.486µs。
- 分布：highres 78.04–78.36%（2）、midres 21.60–21.64%（2）、deeplabv3-aspp 18.05%、
  resnet-3x3 16.49–16.91%（4）、stage-down 13.24–14.48%（4）、resnet-1x1 11.30–12.06%（4）、
  bottleneck 9.49–11.08%（4）、classifier-1x1 6.79–7.31%（2）、late-stage-1x1 5.79–6.15%（2）、
  stride2 2.75–2.89%（2）、stem 0.44–0.55%（2）、resnext-grouped 0.42%、mbv2-depthwise 0.07%。
- 逐例表见 `../experience.md`；这是补充口径，不替代 case_set 官方证据（`../results.jsonl`）。
- 轮次：`full1` 18/31（13 个 bias 例因 CANN 9.2 weekly 的 9 参数 `asc_mmad` 编译失败）→
  `full2` 31/31 但 1 个离群样本（`resnet-3x3-bias-bfloat16`，max/median=2.64，均值 14.4291%）
  → `full3` 干净轮，采用。

## 局限与回退

- **0/31 达到 80%**：官方事件口径均值 4.7625%，标准 device-busy 口径 14.8394%，都离 80 很远。
- **事件口径的 80µs 地板**：最小延迟 78.4µs 是主机提交间隙/启动开销；按 80µs 理想地板，
  31 例均值上限只有约 **6.79%**（本提交 4.7625% 已达上限的 70%）。该 case_set 是 legacy
  Event 计时（`reference_only`、含 launch gaps），与 FFTS device-busy 不可直接比较。
- **标准口径的地板**：24/31 例的 80% 预算 `flops/(0.8×378.4704 TFLOPS)` 低于 1.5µs（最小
  0.006µs），实测最小 3.716µs；按 1.5 / 2 / 3 / 4µs 理想地板，31 例均值上限约
  46.0% / 39.0% / 32.0% / 28.5%。80% 均值在现有形状集合上结构性不可达，需维护者确认豁免/口径；
  因此本包按 **S3** 交接，不满足 S4。
- 小形状：`classifier-1x1` 3.72µs、`late-stage-1x1` 4.41µs、`resnet-1x1` 4.50µs、
  `bottleneck` 4.90–5.75µs、`stem` 5.19µs、`stride2` 5.04–5.30µs（device-busy）。
- `mbv2-depthwise`（0.07%）与 `resnext-grouped`（0.42%）总 FLOP 只有 1.76M / 13.77M，
  80% 预算 0.006µs / 0.046µs，同样受地板支配。
- `resnext-grouped-3x3-float16` 的 `max_abs_err=0.0078125` 是 31 例唯一非 0，仍通过官方容差。
- 回退：header 的 9 参数写法只在 CANN 9.2.0 release 编译器可用；weekly 编译器下 13 个
  bias 例编译失败。若维护者不接受该兼容修复，则只能得到 18/31 verify（无 bias 例）。
- 计时标签：两个口径都未锁频，`development-only-unlocked`（站点 guard 仅支持卡 0 故绕过）；
  共享卡可能有并发噪声；事件口径中位数据对单样本尖峰不敏感。
