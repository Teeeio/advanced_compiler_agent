# SSDChunkCouplingFwdOp 候选复现说明

路线：AscendNPU-IR。候选实现为本轮 perf17 内核快照 `_ssd_chunk_coupling_kernel.py`（sha256 `11050f01863516c7a6eb92be63f601ba2105980b896710c35050c063979279bf`）。它相对 perf13 部署件（`256677b3…`，见 `operators/SSDChunkCouplingFwdOp/kernel/` 快照）只给三条调优路径的 C、B GM→L1 `T.copy` 增加 `l2_cache_ctrl` 缓存提示（row_panel / persistent：C、B 均 `NOTALLOC_KEEP`；half_panel：C `NOTALLOC_KEEP`、B `NORMAL_PREF`），不改计算、掩码、零填充、输出写回与网格；归一化 `asc_load_l2_cache_mode` 后生成源码与基线逐字节相同。

## 依赖与加载

- 平台：Ascend950PR_9579；CANN 9.2.1（`env-950pr.sh` 在站点 9.2.0/9.1.0 路径不存在时自动回退 9.2.1）；Python 3.12.16、torch 2.13.0+cpu、torch_npu 2.13.0.rc1、TileLang 0.1.15。
- 将本目录的 `_ssd_chunk_coupling_kernel.py` 放到运行树的 `tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py`（覆盖同位置 perf13 旧版）；或用于替换 `operators/SSDChunkCouplingFwdOp/kernel/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` 快照。

## 精度与回归

- 精度门：在运行树 `examples/TileOPs` 目录执行 `python _ssd_chunk_coupling_kernel.py --level all`。perf17 候选结果：L0 9/9、L1 8/8、L2 4/4、boundary 10/10，`max_diff=0.125`，`[PRECISION_PASS]`。
- 回归测试：`python -m pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q`（perf13 生产回归 8 passed；perf17 正式 8/8 回归待补）。

## 性能口径与限制

- perf17 数据为 `msopprof --launch-count=1 --warm-up=0 --kernel-name=main` 的 `OpBasicInfo.csv` `Task Duration(us)`，同窗口交错 A/B 开发口径（未锁频；780m/2p7b 取 9 轮中位，grouped 取 5 轮中位），不是官方 3/15 锁频协议（`benchmark_ascend.py --clock-config`）：本机缺 `/site/ascend950-clocks.json`，且 `npu_guard` 期望 `/dev/davinci0` 而本机只有 `/dev/davinci1`，官方 `measured` 记录待合规环境补测。
- 780m 与 2p7b 两例 MBU 未达 90%（约 52%、73%），整算子等权平均达标依赖 grouped 例（166%）；grouped 名义 MBU 超过 100% 来自 1.6 TB/s 名义分母口径，非缺陷。
- GPU 参考对照因本机无 GPU 未执行。
- 原始 perf17 证据（msopprof 日志、`profiles/final_mbu_summary.json`、`perf_records.jsonl`）保留在旧交付仓 `tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf17/perf_opt/`，未随本次提交上传。
