# FusedTopKFwdOp 候选实现说明（S3）

## 来源与范围

`candidate/fused_topk.py` 是本轮 AscendNPU-IR（TileLang Ascend）路线的 `FusedTopKFwdOp`
kernel，基于 TileOPs-ascend950 `ascend950` 分支 2362d1e 的
`src/tileops/kernels/ascend/moe/fused_topk.py`（工作区快照 `work/fusedtopk/snap-r1/`），
在其上做两处改动：

1. **选择只看顺序**：无 `correction_bias` 时 sigmoid / softmax 与 logits 严格同序，选择阶段直接用
   原始 logits；权重仍从原始 logits 重新算 sigmoid / exp 并归一化（`renormalize=True` 时
   softmax 不再需要整行 `exp` 求和，只保留 `l_max`）。`with_bias=True` 的分支保持原路径。
2. **选择循环内层展开**：`T.serial(elems_per_thread)` → `T.unroll(...)`，让每 lane 的
   local score 下标成为编译期常量，避免动态下标导致的栈溢出/循环开销。

| 文件 | sha256 | 计入 candidate 指纹 |
|---|---|---|
| `fused_topk.py` | `55ee70118db325feb7ca94ac7d0444dd893198666b4669eafa52f995d603e615` | 是 |
| `README.md` | —（说明文件，不计入） | 否 |

## 依赖与加载

- Python 3.12.9、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15、CANN 9.2.0，Ascend950PR_9579。
- 依赖 `tileops.kernels.kernel_base.Kernel`、`tileops.kernels.moe.call_spec`
  （`FusedTopKCall` / `FusedTopKFwdInterface`）、`tileops.backend.register_kernel_type`。
- 将 `fused_topk.py` 放回 `src/tileops/kernels/ascend/moe/fused_topk.py`，并像
  `environment.json.implementation_modules` 那样导入
  `tileops.kernels.ascend` / `tileops.kernels.ascend.moe` / `tileops.kernels.ascend.moe.fused_topk`
  以注册实现。

## 复现口径

- 官方 17 例全部 verify + measure（`kimi-k2`、`qwen3-235b`、`ds-v3-grouped`，bfloat16/float16/float32，
  有无 correction_bias，T=1..4096）。
- 计时：官方 `benchmarks.ascend.runner` + `ProfilerTimer`，预热 3、采样 15、1 GiB flush、
  `mean_device_busy_union_ms`，卡 6，`development-only-unlocked`（不锁频）。
- 结果与逐例记录见 `../results.jsonl` 与 `../environment.json`，经验见 `../experience.md`。

## 已知限制

- 90% MBU 目标不可达：17 例平均 `declared_bytes` 约 0.59 MB，14/17 例 kernel 仅 3–12µs，
  落在 ~3µs 的设备调度/发射地板；按 3µs 地板算全量均值上限约 12.3%（2µs 约 18.0%）。
- 3 个 T=4096 例（kimi-k2 / qwen3-235b / ds-v3-grouped）是 top-k 选择段（8 轮 argmax + 2 次
  warp reduce/轮）计算受限，不是 HBM 带宽受限（roofline 仅 0.8–2.1µs）。
- 共享卡上偶发 profiler 离群（设备忙碌区间被拉长而 AIV cycles 正常），见 `../experience.md`。
