# MHADecodePagedWithKVCacheFwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/attention/__init__.py`
- `src/tileops/kernels/ascend/attention/mha_paged_decode.py`

## 代码和环境

- 来源：v9 最终生产快照 `mha_paged_decode.py`（md5 `b1937bc37200d7926108abd5b67143ed`，标准 `tileops.kernels` 接口；新仓库算子名 `MHADecodePagedWithKVCacheFwdOp`）
- 文件 sha256：
  - `attention/__init__.py` `f7a238cf3ecb07be7540d174647167f07f45a6e26b26a89e271ca2be90eb67b3`
  - `mha_paged_decode.py` `b45334b3e9c437058d1f9c03a848947b01d5df630994aa407b194e6206a77d3e`
- 技术路线：`AscendNPU-IR`（TileLang Ascend 后端）
- 环境口径：Ascend950PR_9579；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15；CANN/RUNTIME/COMPILER/TOOLKIT/OPP 均为 9.2.0
- 当前阶段：S3 性能优化（开发口径 `development-only-unlocked`）；已完成全量开发口径复验，结果见上级 `environment.json` 与 `results.jsonl`

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，将本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`，核对文件 sha256 等于上方候选指纹，保留其余模块。随后在 `TileOPs-ascend950` 内运行官方 runner：

```bash
python scripts/benchmark_ascend.py \
  --owner guoyihua/mha-paged-verify --run-dir /tmp/mha-paged-verify \
  --op MHADecodePagedWithKVCacheFwdOp --verify-only
```

本轮已完成开发口径全量复验并如实记录 `protocol: development-only-unlocked`；等待维护者按正式锁频协议复测。
