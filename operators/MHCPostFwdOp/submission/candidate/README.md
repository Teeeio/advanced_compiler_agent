# MHCPostFwdOp OpenTileIR 候选复现说明

## 依赖与边界

- 路线：Triton + OpenTileIR（OpenTile 3.6.0 锁定快照；CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0rc1、Python 3.12.9）。
- 候选文件：`MHCPostFwdOp.py`（最终 OpenTileIR 实现）与 `opentile_runner.py`（官方 runner 适配器，导出 `factory(op_name, case)`）。
- 仅提交本算子实现与适配器，不包含私有编译器补丁、缓存、二进制或共享框架改动。

## 加载与复现

在 `TileOPs-ascend950` 仓库根目录执行官方 runner，并将本候选目录加入 `PYTHONPATH`：

```bash
export PYTHONPATH="operators/MHCPostFwdOp/submission/candidate:$PYTHONPATH"
python scripts/benchmark_ascend.py --owner guoyihua --run-dir <新建目录> \
  --op MHCPostFwdOp --implementation-factory opentile_runner:factory --verify-only
```

去掉 `--verify-only` 并按新仓规则提供 `--clock-config` 可进行正式计时；开发阶段需按 `docs/guides/stages.md` 记录 `environment.json` 与 `results.jsonl`，逐例保留原始 15 个采样。

## 用例范围与计时口径

- 官方用例：3 例；本候选的本地 Stage 4 开发记录覆盖这些用例，代表 ID 包括 hidden-1280、hidden-1920、hidden-2560。
- 本地开发测量使用 msopprof Task Duration 最小值（或 DeltaNetChunkBwdOp 的整算子 Event 最小值，详见 experience.md），用于版本筛选；**尚未按新仓官方 3/15/1GiB ProfilerTimer 协议复测**，因此当前提交为 S1，不填写或复用旧路线的 environment/results。

## 已知限制

三个官方 case 数据量仅 23–184 KB，耗时主要由 launch 与调度地板决定；BLOCK=512 在 hidden-1920 上观察到回退，不能声称全量提升。本地测量为共享卡开发口径，未做官方 3/15/1GiB 采样，也未与现有 AscendNPU-IR 3.552% MBU 的新协议结果对照。
