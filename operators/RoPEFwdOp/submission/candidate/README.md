# RoPEFwdOp 候选复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织，仅覆盖三个内核文件：

- `src/tileops/kernels/ascend/rope/rope.py`（单头与通用多头路径：grid 64→56、输入/输出 L2 提示）
- `src/tileops/kernels/ascend/rope/_batched.py`（neox 多头 batched 路径：grid 64→56、L2 提示、`job < jobs` 越界保护）
- `src/tileops/kernels/ascend/rope/staged.py`（interleaved 多头 staged 路径：blocks 64→56、L2 提示）

## 环境

Ascend950PR_9579；CANN、RUNTIME、COMPILER、TOOLKIT、OPP 均为 9.2.0，DRIVER 25.7.rc1.10；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15。完整记录见上级 `environment.json`。

## 加载与复验

在公开仓库 `Teeeio/advanced_compiler_agent` 的 `team` 快照（本次基于 `4521a3d`）中，把本目录 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`；其余文件保持原样：

```bash
cp -r candidate/src/. TileOPs-ascend950/src/
```

覆盖后官方用例可从 `TileOPs-ascend950` 目录复现（当前 team 快照存在 `GLAChunkFwdOp` 重复注册，导致 `tileops.ascend` 后端加载失败；本机测量脚本对该重复注册做了跳过 shim，未修改仓库文件，等维护者修复该重复注册后可直接用官方 `benchmark_ascend.py` 复验）：

```bash
python -B scripts/stages/check.py RoPEFwdOp
python -B scripts/stages/check.py RoPEFwdOp --preview
```

本轮实测使用 `benchmarks.api.cases("RoPEFwdOp")` 的官方 7 例（固定种子 `sha256("RoPEFwdOp::<case_id>")[:4]`）、`workloads.numerics.verify` 官方 Verify 与 3/15 开发口径采集（预热 3、1 GiB flush、15 次 profiler 采样、设备忙时区间并集均值）。

## 实测结果与限制

- 官方 7 例 Verify 全部通过（`checked_outputs=1/1`），逐例 max_abs_err：0 / 2.38e-07 / 0 / 0 / 0 / 0 / 4.77e-07。
- 平均 MBU 34.063% → **61.074%**（基线 team 实现对比），未达到 90% 目标，按规则以 S3 `optimization` 提交。
- 限制：7 例中 5 个小用例受设备忙时/搬运地板限制（524KB 纯拷贝地板 2.459 µs → 最高 MBU 13.3%）；2d 用例受 64MiB 纯拷贝地板 22.885 µs（最高 MBU 183.3%）限制；7 例纯拷贝理论上限均值约 73–76%，当前用例集下 90% 目标不可达，需维护者确认口径。未采用 `interleaved` 多头改走 `_batched` 的方案（实测退化到 53.86 µs，已回退保留 `staged` 路径）。
