# FusedMoESharedExpertFwdOp · 迁移交接

原迁移作者为lixing（旧登记 lihang），wangsicheng接手，wuzhipeng 代整理。路线为 AscendNPU-IR。此处记录 S1 源码，尚未在本轮环境运行。

## 加载

使用[公开基座 43376c19](https://github.com/xiaolv-667/advanced_compiler_agent/tree/43376c19a37a2e508d2741dd9140585365466ef1/TileOPs-ascend950) 的独立副本。将本目录下的 `src/` 按同名相对路径覆盖到该副本的 `TileOPs-ascend950/src/`，保留基座其余模块。每个算子单独装载。在计时前核对 Python 实际加载路径、注册名和候选摘要，不能用未覆盖的默认实现代替。来源为旧仓 43376c19。

- `src/tileops/kernels/ascend/moe/shared_expert_kernel.py`
- `src/tileops/kernels/ascend/moe/shared_expert.py`
- `src/tileops/kernels/ascend/moe/grouped_gemm.py`
- `src/tileops/ops/moe/fused_moe_shared_expert.py`
- `src/tileops/ops/moe/shared_expert_mlp.py`
- `src/tileops/ops/moe/routed_expert/fused_routed_expert.py`

## 复验

在新仓用 `python -B scripts/stages/check.py FusedMoESharedExpertFwdOp --describe` 取全量 23 例的参数、种子和输出。对齐 Ascend950PR_9579、CANN 全组件 9.2.0、Python 3.12.9、TileLang 0.1.15、torch 2.13.0+cpu 和 torch-npu 2.13.0.rc1，单独记录驱动。

在已获调度的设备上，按新仓 docs/reproduce.md 核对设备锁及可见卡。设置 RUN_OWNER 和一个未使用的绝对路径 RUN_DIR，在上述独立副本的 TileOPs-ascend950 目录运行全量正确性检查。

```bash
python scripts/benchmark_ascend.py --owner "${RUN_OWNER:?}" --run-dir "${RUN_DIR:?}" --op FusedMoESharedExpertFwdOp --verify-only
```

核对真正执行的后端、所有输出和用例覆盖。通过后另建结果目录，按新仓协议预热 3 次、计时 15 次，每次清洗 1 GiB，取设备忙碌区间并集耗时。按 1.6 TB/s 复算逐例 MBU，再等权平均。未验证环境、完整性与运行路径前不计成绩。

历史实现摘要为 65 位，不改写原摘要。尚缺同批输入的逐例 active_experts 及完整输出校验。先核对第七轮实际加载的整条调用链。在新环境记录每例真实活跃专家数、全部输出及计时。
