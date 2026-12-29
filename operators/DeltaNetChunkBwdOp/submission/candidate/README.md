# DeltaNetChunkBwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/linear_attention/__init__.py`
- `src/tileops/kernels/ascend/linear_attention/deltanet_bwd.py`
- `src/tileops/kernels/ascend/linear_attention/deltanet_bwd_dual.py`
- `src/tileops/kernels/ascend/linear_attention/deltanet_bwd_split.py`
- `src/tileops/kernels/ascend/linear_attention/deltanet_bwd_wide.py`
- `src/tileops/kernels/ascend/linear_attention/deltanet_bwd_fused.py`
- `src/tileops/kernels/ascend/linear_attention/deltanet_forward.py`
- `src/tileops/kernels/ascend/linear_attention/deltanet_prepare.py`

## 代码和环境

- 来源：DeltaNetBwd 最终收口生产快照（第七阶段后冻结版本；对应 `TileOPs` 标准接口实现）
- 文件 sha256：
  - `linear_attention/__init__.py` `a4333307d18acde26d283732e448913a074cd96302c4494ce90e9b7954527516`
  - `deltanet_bwd.py` `1fea31d1d81e1f0ef08d3df0acaf9022eacf8e51279e979315fab898a27545a4`
  - `deltanet_bwd_dual.py` `a20215903f2aa010961e64e4045c63e4e2b6da07d32b6a350bd8386e6ba069a2`
  - `deltanet_bwd_split.py` `e4a882e45890edf299966b1a7c801775176dec8286e0c40f1d7fd42fa2419cc4`
  - `deltanet_bwd_wide.py` `db3810873e96d487941616926d4a3af3a466bdbd07671efc85925ca06671f30c`
  - `deltanet_bwd_fused.py` `7c22cecccbb07c3b894c1ecaa74463ed829b1c0c31f656ad3242cbcdda95ccbd`
  - `deltanet_forward.py` `4df98053e867d0057da5f6e1c213517b1da3ca9d704933c58c332f93270f0caf`
  - `deltanet_prepare.py` `b05370a46944d2619ea250eef3d1466877a86638d124eb6786a684a5bc946270`
- 技术路线：`AscendNPU-IR`（TileLang Ascend 后端）
- 环境口径：Ascend950PR_9579；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15；CANN/RUNTIME/COMPILER/TOOLKIT/OPP 均为 9.2.0
- 当前阶段：S3 性能优化（开发口径 `development-only-unlocked`）；已完成全量开发口径复验，结果见上级 `environment.json` 与 `results.jsonl`

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，将本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`，核对各文件 sha256 等于上方候选指纹，保留其余模块。随后在 `TileOPs-ascend950` 内运行官方 runner：

```bash
python scripts/benchmark_ascend.py \
  --owner guoyihua/deltanet-chunk-bwd-verify --run-dir /tmp/deltanet-chunk-bwd-verify \
  --op DeltaNetChunkBwdOp --verify-only
```

本轮已完成开发口径全量复验并如实记录 `protocol: development-only-unlocked`；等待维护者按正式锁频协议复测。
