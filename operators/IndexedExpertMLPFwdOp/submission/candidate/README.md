# IndexedExpertMLPFwdOp · 950PR 开发复测

原迁移作者 lixing（旧登记 lihang），wangsicheng 接手，wuzhipeng 协助复测和整理。保留原 AscendNPU-IR 候选。

## 加载

使用[公开基座 43376c19](https://github.com/xiaolv-667/advanced_compiler_agent/tree/43376c19a37a2e508d2741dd9140585365466ef1/TileOPs-ascend950) 的独立副本。将本目录下的 `src/` 按同名相对路径覆盖到该副本的 `TileOPs-ascend950/src/`，保留基座其余模块。每个算子单独装载。在计时前核对 Python 实际加载路径、注册名和候选摘要，不能用未覆盖的默认实现代替。来源为交付内核与现场适配层。

- `src/tileops/kernels/ascend/moe/indexed_expert.py`
- `src/tileops/kernels/ascend/moe/indexed_expert_kernel.py`

将独立副本的 `TileOPs-ascend950/src` 和 `TileOPs-ascend950` 依次放在 Python 模块搜索路径最前，使用独立编译缓存。导入 `tileops.ascend`，执行 `tileops.backend.registry.ensure_loaded()`。按 `../environment.json` 的 `loaded` 核对模块及 SHA-256，路径均相对基座的 `TileOPs-ascend950`。再比对 `registrations` 和 `op.iter_kernels()`。

## 全量正确性

在新仓用 `python -B scripts/stages/check.py IndexedExpertMLPFwdOp --describe` 取全量 8 例的参数、种子和输出。对齐 Ascend950PR_9579、CANN 全组件 9.2.0、Python 3.12.9、TileLang 0.1.15、torch 2.13.0+cpu 和 torch-npu 2.13.0.rc1，单独记录驱动。

在已获调度的设备上，按新仓 docs/reproduce.md 核对设备锁及可见卡。设置 RUN_OWNER 和一个未使用的绝对路径 RUN_DIR，在上述独立副本的 TileOPs-ascend950 目录运行全量正确性检查。

```bash
python scripts/benchmark_ascend.py --owner "${RUN_OWNER:?}" --run-dir "${RUN_DIR:?}" --op IndexedExpertMLPFwdOp --verify-only
```

以上命令用于独立检查正确性。开发实测的加载与计时入口如下。驱动为 25.7.rc1.10，Python 由 Clang 20.1.0 构建，未锁频，未核实宿主机独占。

## 开发复测步骤

1. 以 team `485587ad0e8435f3f2872ebcb4575225a5b238c1` 的冻结清单为准。按 `tileops.manifest.load_workloads` 与 `dtype_cases` 展开全部 8 例。用 `benchmarks._cases.moe.ENTRIES["IndexedExpertMLPFwdOp"]` 的 binder 绑定实现，按 `../results.jsonl` 的每个种子执行 `torch.manual_seed`，再构造该例算子。
2. 调用 `benchmarks.ascend.runner.benchmark_case`，先对全部用例执行 `verify_only=True`，通过后按相同种子逐例校验并计时。先核对路由统计、门控、下投影、加权归约四个注册项。t1 直接执行 `direct` 路径，跳过路由统计。t32、t64 先执行 `route_stats_forward` 再进入 `grouped` 路径。计时覆盖整个算子，t1 每窗 5 个设备内核，其余每窗 6 个。按 `eval_roofline()` 和冻结清单核对声明字节数，不从耗时反推活跃专家数。
3. 每次按 runner 的 reset 回调恢复输入，刷新 1 GiB 缓存并同步。每例预热 3 次，只跟踪最后一次预热的后端调用。再采集 15 个 FFTS 窗口，每窗执行一次算子并同步。用 `benchmarks.ascend.timing._parse_ffts_profile` 统计设备忙碌区间并集，缓存刷新在窗口外。
4. 核对 `../results.jsonl` 的输入、输出、`backend` 和 15 个 `samples_ms`。逐例按 `声明字节数 ÷ 平均耗时（秒）÷ 1.6e12 × 100` 计算 MBU，再对 8 例等权平均。保留全部样本和原始百分比，不截断到 100%。
