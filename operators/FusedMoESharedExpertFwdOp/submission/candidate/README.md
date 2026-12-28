# FusedMoESharedExpertFwdOp · 950PR 开发复测

原迁移 lixing，接手 wangsicheng，本次优化与复测 wuzhipeng。保留原任务负责人。

1. 在[公开基座 43376c19](https://github.com/xiaolv-667/advanced_compiler_agent/tree/43376c19a37a2e508d2741dd9140585365466ef1/TileOPs-ascend950) 的独立 TileOPs-ascend950 副本上按路径覆盖本目录 src 下的 7 个文件。新增的 `kernels/ascend/gemm/grouped.py` 需要与 `kernels/ascend/moe/grouped_gemm.py` 一起加载。
2. 在环境清单指定的虚拟环境中，用独立编译缓存核对 7 个模块的摘要和加载路径。检查逻辑设备映射及空闲状态。
3. 依据 team 485587ad0e8435f3f2872ebcb4575225a5b238c1 中本算子的 23 例及 results.jsonl 所列种子，先校验所有预期输出。无共享权重时共享输出须为 None。
4. 每次调用前刷新 1 GiB。按各例先预热 3 次、再用 15 个 FFTS 窗口的设备忙时并集求平均。排除缓存刷新，保留全部慢样本。按实际激活专家数重算声明字节，峰值 1.6 TB/s，最后对 23 个 MBU 等权平均。

## 复现入口

将基座根目录和其中的 `src` 加入 Python 搜索路径。加载 `tileops.ascend` 并检查 `registry.ensure_loaded()` 的注册结果与 `../environment.json` 一致。清单中的模块路径相对于基座根目录。Python 3.12.9 使用 Clang 构建，本次未锁频，未确认宿主机独占。

按 `tileops.manifest.load_workloads` 和各自的 `dtype_cases` 展开用例。使用 `benchmarks._cases.moe.ENTRIES["FusedMoESharedExpertFwdOp"]` 的 binder，设置对应的 `torch.manual_seed` 后调用 `benchmarks.ascend.runner.benchmark_case`。先全量执行 `verify_only=True`，再以相同种子和输入规则逐例计时。计时包含共享分支、路由分支和写回，同一窗口中重叠的时间只计算一次。

按每例 `routed_experts` 的 `topk_ids` 去重，核对 `expert_ids` 和 `active_experts`。用任务清单的固定字节数加上每专家字节数乘实际激活专家数，与 `eval_roofline()` 的结果对照。对比 `../results.jsonl` 中的每例设备样本和预期输出数。
