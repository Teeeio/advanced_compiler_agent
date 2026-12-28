# AddFwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/elementwise/arithmetic.py`

## 代码和环境

- 来源：`yyttt6/TileOPs` 分支 `ascend950`，基线 commit `10f335b`，生效 kernel commit `4230fb7`
- 文件 sha256：`5cea465433831dd444c7f7441837c162c29c42c9ddf89fb4d19b514addf118cf`
- 技术路线：`AscendNPU-IR`（TileLang Ascend 后端）
- 环境口径：Ascend950PR_9579；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15；CANN/RUNTIME/COMPILER/TOOLKIT/OPP 均为 9.2.0
- 当前阶段：S4 验收候选（开发口径 `development-only-unlocked`）；已用上述环境全量复验 12 例，`environment.json` 与 `results.jsonl` 见上级目录

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，将本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`，核对其 sha256 等于上方候选指纹，保留其余模块。随后在 `TileOPs-ascend950` 内运行官方 runner：

```bash
# 正确性（不计量，不需要锁频配置）
python scripts/benchmark_ascend.py \
  --owner guoyihua/add-verify --run-dir /tmp/add-verify \
  --op AddFwdOp --verify-only

# 正式性能（需要站点审核通过的锁频配置）
python scripts/benchmark_ascend.py \
  --owner guoyihua/add-perf --run-dir /tmp/add-perf \
  --clock-config /site/ascend950-clocks.json --op AddFwdOp
```

本轮已在共享卡 1 以开发口径（未锁频）实测；它不是正式锁频协议 `ascend950-profiler-locked-v1`，等待维护者复验。

## 结果核对

官方用例清单可用 `python -B scripts/stages/check.py AddFwdOp --describe` 查看，共 12 例。本轮开发口径实测 12/12 正确（`max_abs_err` 均为 0），平均 MBU 95.441%；每例按预热 3 次、flush 1 GiB、采样 15 次、`mean_device_busy_union_ms` 记录，`environment.json` 标注 `protocol: development-only-unlocked`，`artifact_sha256` 等于当前 `candidate_sha256`。等待维护者按正式锁频协议复测。
