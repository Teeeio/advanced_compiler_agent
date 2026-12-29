# TopPMaskFwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/sampling/masks.py`
- `src/tileops/kernels/ascend/sampling/radix_reduce.py`

## 代码和环境

- 来源：`yyttt6/TileOPs` 分支 `ascend950`，基线 commit `10f335b`，生效 kernel commit `4230fb7`；v13 快照
- 文件 sha256：
  - `masks.py` `b2d993eb5daf36210694845e0d5142b91ba3fd51d58e0c4cd4e26d3b6a16dfcf`
  - `radix_reduce.py` `f42f12a55663c874c86c75c68566af21ad9b4d120c6cc1d8b61ef432e4d92205`
- 技术路线：`AscendNPU-IR`（TileLang Ascend 后端）
- 环境口径：Ascend950PR_9579；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15；CANN/RUNTIME/COMPILER/TOOLKIT/OPP 均为 9.2.0
- 当前阶段：S3 性能优化（开发口径 `development-only-unlocked`）；已完成全量开发口径复验，结果见上级 `environment.json` 与 `results.jsonl`

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，将本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`，核对各文件 sha256 等于上方候选指纹，保留其余模块。随后在 `TileOPs-ascend950` 内运行官方 runner：

```bash
python scripts/benchmark_ascend.py \
  --owner guoyihua/top-p-mask-verify --run-dir /tmp/top-p-mask-verify \
  --op TopPMaskFwdOp --verify-only
```

本轮已完成开发口径全量复验并如实记录 `protocol: development-only-unlocked`；等待维护者按正式锁频协议复测。
