# MoEExpertMLPFwdOp 复现说明

本目录保存候选实现，按 `TileOPs-ascend950/src/` 的相对路径组织：

- `src/tileops/kernels/ascend/moe/grouped_gemm.py`
- `src/tileops/kernels/ascend/moe/pre_permute.py`
- `src/tileops/kernels/ascend/moe/post_permute.py`
- `src/tileops/kernels/moe/call_spec.py`
- `src/tileops/ops/moe/staged.py`
- `src/tileops/ops/moe/routed_expert/fused_routed_expert.py`

## 代码和环境

- 来源：`yyttt6/TileOPs` 分支 `ascend950`，基线 commit `10f335b`，生效 kernel commit `4230fb7`；MoE 封板收口版本（R27）
- 文件 sha256：
  - `grouped_gemm.py` `b791ef7ae3eafa481149487589acdcc4b11e3dff865c9785270dfc2b48fb07e4`
  - `pre_permute.py` `f22da21e577856d3fb8dd04df139b7e4d420f0d33fe7d5e92f7a93bfda9231d7`
  - `post_permute.py` `fb98d154f564254add6896ba97118ded862cb15cbb12623b42a13f16d4c07d49`
  - `call_spec.py` `5ba4b2c0aafbaf299d9d59351c3172788d4214379c216221d87a643bc216e600`
  - `staged.py` `5ba6b63d3f6131d6590031cce3b3c5d6c718035710388e645d6c2d00e98a2bd1`
  - `fused_routed_expert.py` `9bb6981d132546c6cbcc422c110af11f8a1ca29d87d38afeaebdd2fd64ec3123`
- 技术路线：`AscendNPU-IR`（TileLang Ascend 后端）
- 环境口径：Ascend950PR_9579；Python 3.12.9；torch 2.13.0+cpu；torch_npu 2.13.0.rc1；TileLang 0.1.15；CANN/RUNTIME/COMPILER/TOOLKIT/OPP 均为 9.2.0
- 当前阶段：S4 验收候选（开发口径 `development-only-unlocked`）；已用上述环境全量复验 11 例，`environment.json` 与 `results.jsonl` 见上级目录

## 加载与复验

在独立目录检出公开仓库 `xiaolv-667/advanced_compiler_agent` 的提交 `43376c19a37a2e508d2741dd9140585365466ef1` 中的 `TileOPs-ascend950` 目录，将本目录下的 `src/` 按同名相对路径覆盖到 `TileOPs-ascend950/src/`（六个文件需同时替换），核对各文件 sha256 等于上方候选指纹，保留其余模块。其中 `call_spec.py` 提供 `fuse_tile_m`、`tile_override`、`uniform_path` 字段，`staged.py` 与 `fused_routed_expert.py` 传递均匀/随机路由控制，缺失会导致属性错误或回退到旧调度。随后在 `TileOPs-ascend950` 内运行官方 runner：

```bash
# 正确性（不计量，不需要锁频配置）
python scripts/benchmark_ascend.py \
  --owner guoyihua/moe-expert-mlp-verify --run-dir /tmp/moe-expert-mlp-verify \
  --op MoEExpertMLPFwdOp --verify-only

# 正式性能（需要站点审核通过的锁频配置）
python scripts/benchmark_ascend.py \
  --owner guoyihua/moe-expert-mlp-perf --run-dir /tmp/moe-expert-mlp-perf \
  --clock-config /site/ascend950-clocks.json --op MoEExpertMLPFwdOp
```

本轮已在共享卡 1 以开发口径（未锁频）实测；它不是正式锁频协议 `ascend950-profiler-locked-v1`，等待维护者复验。

## 结果核对

官方用例清单可用 `python -B scripts/stages/check.py MoEExpertMLPFwdOp --describe` 查看，共 11 例。本轮开发口径实测 11/11 正确（全部输出检查完整，最大绝对误差 9.5e-7～0.25），平均 MBU 90.868%；每例按预热 3 次、flush 1 GiB、采样 15 次、`mean_device_busy_union_ms` 记录，`environment.json` 标注 `protocol: development-only-unlocked`，`artifact_sha256` 等于当前 `candidate_sha256`。等待维护者按正式锁频协议复测。
