# DeltaNetFwdOp · 迁移交接

原迁移作者为 lixing（旧登记 lihang），wangsicheng 接手，wuzhipeng 代整理并复测。路线为 AscendNPU-IR。沿用 #65 的两份源文件，2026-12-30 完成 18 例开发测量。见[实测环境](../environment.json)、[逐例样本](../results.jsonl)与[瓶颈分析](../experience.md)。

## 加载

使用[公开基座 43376c19](https://github.com/xiaolv-667/advanced_compiler_agent/tree/43376c19a37a2e508d2741dd9140585365466ef1/TileOPs-ascend950) 的独立副本。将本目录下的 `src/` 按同名相对路径覆盖到该副本的 `TileOPs-ascend950/src/`，保留基座其余模块。每个算子单独装载。在计时前核对 Python 实际加载路径、注册名和候选摘要，不能用未覆盖的默认实现代替。来源为旧仓 43376c19。

- `src/tileops/kernels/ascend/linear_attention/deltanet_fwd_kernel/_deltanet_chunked.py`
- `src/tileops/kernels/ascend/linear_attention/deltanet_fwd.py`

## 复现开发测量

在新仓用 `python -B scripts/stages/check.py DeltaNetFwdOp --describe` 取全量 18 例的参数、种子和输出。对齐 Ascend950PR_9579、CANN 全组件 9.2.0、Python 3.12.9、TileLang 0.1.15、torch 2.13.0+cpu 和 torch-npu 2.13.0.rc1，单独记录驱动。

本次驱动为 25.7.rc1.10。在隔离副本的 `workloads/linear_attention/deltanet.py` 中，仅对 NPU 预填充的 FLA 0.5.2 参考调用指定 `chunk_size=16`，解码保持 `fused_recurrent`。原 64 阶合并路径曾报 UB 未对齐，勿在共享卡重放故障。先比对 [environment.json](../environment.json) 的 `reference_sha256`、`loaded` 和 `artifact_sha256`。参考配置未获正式确认，不改公共基准。

在已获调度的设备上，按新仓 docs/reproduce.md 核对设备锁及可见卡。设置 RUN_OWNER 和一个未使用的绝对路径 RUN_DIR，在上述独立副本的 TileOPs-ascend950 目录运行全量正确性检查。下面的命令只做验精，不会生成本轮计时归档。

```bash
python scripts/benchmark_ascend.py --owner "${RUN_OWNER:?}" --run-dir "${RUN_DIR:?}" --op DeltaNetFwdOp --verify-only
```

核对 18 例的实际后端、主输出和末状态。两阶段各核对 12 次预填充的 16 阶求逆及同步结果。开发计时每例预热 3 次、采样 15 次，每次清洗 1 GiB，取设备忙碌区间并集耗时。用每例平均耗时和 1.6 TB/s 复算 MBU，再等权平均。原始计时样本见 `results.jsonl` 的 `samples_ms` 和 `records`。

正式复测另按[团队验收口径](../../../../docs/acceptance/README.md)取证。本次未形成完整 pytest、同输入 GPU 对照、三次精度最差值和独占锁频证据。正式计时采用中位数，不能直接沿用此处的开发均值。
