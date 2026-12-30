# DSAPagedFwdOp OpenTileIR 候选复现说明

## 依赖与边界

- 路线：Triton + OpenTileIR（OpenTile 3.6.0 锁定快照；CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0rc1、Python 3.12.9）。
- 候选文件：`DSAPagedFwdOp.py`（最终 OpenTileIR 实现）与 `opentile_runner.py`（官方 runner 适配器，导出 `factory(op_name, case)`）。
- 仅提交本算子实现与适配器，不包含私有编译器补丁、缓存、二进制或共享框架改动。

## 加载与复现

在 `TileOPs-ascend950` 仓库根目录执行官方 runner，并将本候选目录加入 `PYTHONPATH`：

```bash
export PYTHONPATH="operators/DSAPagedFwdOp/submission/candidate:$PYTHONPATH"
python scripts/benchmark_ascend.py --owner guoyihua --run-dir <新建目录> \
  --op DSAPagedFwdOp --implementation-factory opentile_runner:factory --verify-only
```

去掉 `--verify-only` 并按新仓规则提供 `--clock-config` 可进行正式计时；开发阶段需按 `docs/guides/stages.md` 记录 `environment.json` 与 `results.jsonl`，逐例保留原始 15 个采样。

## 用例范围与计时口径

- 官方用例：3 例；本候选的本地 Stage 4 开发记录覆盖这些用例，代表 ID 包括 ds-v32-tp2-1k、ds-v32-32k、ds-v32-mtp-128k。
- 本地开发测量使用 msopprof Task Duration 最小值（或 DeltaNetChunkBwdOp 的整算子 Event 最小值，详见 experience.md），用于版本筛选；**尚未按新仓官方 3/15/1GiB ProfilerTimer 协议复测**，因此当前提交为 S1，不填写或复用旧路线的 environment/results。

## 已知限制

当前纯向量路径未使用 Cube，绝对耗时仍远高于现有 AscendNPU-IR 路线；32k 初始 baseline 因 program 数过多导致 msopprof 动态插桩失败，基线只能用 Event 记录，和 final 的 msopprof 口径并不完全等价。HEAD_BLOCK=16 依赖 H 可被 16 整除，非整除形状走通用回退；BLOCK_K=16 受 UB 约束，32 会超限。尚未做新仓官方采样，不能沿用旧路线成绩。
