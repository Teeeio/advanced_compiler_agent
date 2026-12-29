# MHCPostFwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/sequence_modeling/__init__.py`
- `src/tileops/kernels/ascend/sequence_modeling/mhc_post.py`

## 代码和环境

- 来源：MHCPost 最终生产快照（`TileOPs` 标准接口实现；md5 `de36078d9af0b60d8b76a8ee4a7f4c47`）
- 文件 sha256：
  - `sequence_modeling/__init__.py` `28fd0bf80fa0e667c30ab2def62c95500f53759a5fbeb344075fc90df57d391e`
  - `mhc_post.py` `22b21444a4cc22b024fa094c3ad835ac448155cebd2eb1974cc9f9b4b93f7a10`
- 技术路线：`AscendNPU-IR`（TileLang Ascend 后端）
- 环境口径：Ascend950PR_9579；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15；CANN/RUNTIME/COMPILER/TOOLKIT/OPP 均为 9.2.0
- 当前阶段：S3 性能优化（开发口径 `development-only-unlocked`）；已完成全量开发口径复验，结果见上级 `environment.json` 与 `results.jsonl`

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，将本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`，核对文件 sha256 等于上方候选指纹，保留其余模块。随后在 `TileOPs-ascend950` 内运行官方 runner：

```bash
python scripts/benchmark_ascend.py \
  --owner guoyihua/mhc-post-verify --run-dir /tmp/mhc-post-verify \
  --op MHCPostFwdOp --verify-only
```

本轮已完成开发口径全量复验并如实记录 `protocol: development-only-unlocked`；等待维护者按正式锁频协议复测。
