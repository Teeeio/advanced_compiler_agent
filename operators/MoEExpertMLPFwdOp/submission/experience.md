## 优化原理

MoEExpertMLPFwdOp 是 Ascend 950PR 上的 MoE 专家层前向算子，由两次分组矩阵乘、激活与重排组成。当前候选为 R27 封板配套实现：`grouped_gemm.py` 提供均匀路径 `uniform_path`，按形状选择 prefill/decode 分型 tile，Up GEMM 通过 `T.MixedKernel` + `T.dual_copy` 与门控激活做 CV 融合，权重搬运使用 `NOTALLOC_KEEP` 隔离 L2；分组矩阵乘以 28 个 Cube 核为持久网格，epilogue 使用 512 线程处理元数据、偏置与写回。`pre_permute.py`、`post_permute.py` 与 `staged.py` 提供路由重排和调用透传。

## 实测结果

2026-12-28 在 Ascend950PR_9579、CANN 9.2.0、TileLang 0.1.15 下，按 `development-only-unlocked` 口径（预热 3 次、1 GiB flush、15 个 profiler 样本、`mean_device_busy_union_ms`）全量复测 11 个官方用例：11/11 正确，全部输出检查完整（最大绝对误差 9.5e-7～0.25，符合各自容差）；平均 MBU **90.868%**，达到 90% 目标。代表值：`qwen3-235b-decode-float16` 3182.8 µs / MBU 96.20%，`qwen3-235b-prefill-float16` 4078.4 µs / 82.27%，`ds-v3-decode-float16` 14615.0 µs / 96.93%，`ds-v3-prefill-float16` 15994.4 µs / 91.78%，`gpt-oss-120b-decode-bfloat16` 4189.8 µs / 95.10%，`gpt-oss-120b-prefill-bfloat16` 4812.8 µs / 85.20%。

## 局限与回退

prefill 用例（`qwen3-235b-prefill-*`、`gpt-oss-120b-prefill-bfloat16`、`gpt-oss-20b-prefill-bfloat16`）仍低于 90%，整体过线依赖 decode 用例，平均余量 0.87 个百分点。本次计时未锁频、宿主机独占未核实，需要正式锁频复测确认；此前 R25 旧快照在同一环境只测到 77.86%，说明必须使用 R27 配套文件（含 `call_spec.py`、`staged.py`、`fused_routed_expert.py`）。历史轮次未完成 GPU-vs-NPU 持平对比。

## 下一步

保持当前 R27 候选实现，等待维护者在独占、锁频的 950PR 上按 `ascend950-profiler-locked-v1` 复测 11 例，并核对 `environment.json`、源码指纹与逐例记录。若正式复测低于目标，优先复核 prefill 用例与均匀路径 `uniform_path` 的调度收益，并保留旧实现作回退。
