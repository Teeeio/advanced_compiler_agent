# DSAPagedFwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/attention/__init__.py`
- `src/tileops/kernels/ascend/attention/dsa_cube.py`
- `src/tileops/kernels/ascend/attention/dsa_paged.py`

## 代码和环境

- 来源：`yyttt6/TileOPs` 分支 `ascend950`，基线 commit `10f335b`，生效 kernel commit `4230fb7`；v21 快照
- 文件 sha256：
  - `attention/__init__.py` `8d5fe7db1ee9bee34e9a83465c3a1b43902f681ded83d04a09881e602493bd7b`
  - `dsa_cube.py` `dee263360b794fc905442afcc99496c2b4abb22529d6e6eac74447ae1956f23c`
  - `dsa_paged.py` `3b9f06befbff9085b00ec8a6759f93bece818813ad92dce0d71da5c3600939f5`
- 技术路线：`AscendNPU-IR`（TileLang Ascend 后端）
- 环境口径：Ascend950PR_9579；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15；CANN/RUNTIME/COMPILER/TOOLKIT/OPP 均为 9.2.0
- 当前阶段：S3 性能优化（开发口径 `development-only-unlocked`）；已完成全量开发口径复验，结果见上级 `environment.json` 与 `results.jsonl`
- 指标说明：按团队说明本算子关注 MFU、目标 50%；当前仓库 `scripts/stages/catalog.json` 仍写为 MBU/90%，提交前需请维护者确认并按仓库规则更新，提交者不自行改线

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，将本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`，核对各文件 sha256 等于上方候选指纹，保留其余模块。随后在 `TileOPs-ascend950` 内运行官方 runner：

```bash
python scripts/benchmark_ascend.py \
  --owner guoyihua/dsa-paged-verify --run-dir /tmp/dsa-paged-verify \
  --op DSAPagedFwdOp --verify-only
```

本轮已完成开发口径全量复验并如实记录 `protocol: development-only-unlocked`；等待维护者按正式锁频协议复测。
