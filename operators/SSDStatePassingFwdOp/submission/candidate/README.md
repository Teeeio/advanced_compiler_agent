# SSDStatePassingFwdOp OpenTileIR 候选复现说明

## 依赖与边界

- 路线：Triton + OpenTileIR（OpenTile 3.6.0 锁定快照；CANN 9.2.0、TileLang 0.1.15、torch 2.13.0+cpu、torch_npu 2.13.0rc1、Python 3.12.9）。
- 候选文件：`SSDStatePassingFwdOp.py`（最终 OpenTileIR 实现）与 `opentile_runner.py`（官方 runner 适配器，导出 `factory(op_name, case)`）。
- 仅提交本算子实现与适配器，不包含私有编译器补丁、缓存、二进制或共享框架改动。

## 加载与复现

在 `TileOPs-ascend950` 仓库根目录执行官方 runner，并将本候选目录加入 `PYTHONPATH`：

```bash
export PYTHONPATH="operators/SSDStatePassingFwdOp/submission/candidate:$PYTHONPATH"
python scripts/benchmark_ascend.py --owner guoyihua --run-dir <新建目录> \
  --op SSDStatePassingFwdOp --implementation-factory opentile_runner:factory --verify-only
```

去掉 `--verify-only` 并按新仓规则提供 `--clock-config` 可进行正式计时；开发阶段需按 `docs/guides/stages.md` 记录 `environment.json` 与 `results.jsonl`，逐例保留原始 15 个采样。

## 用例范围与计时口径

- 官方用例：6 例；本候选的本地 Stage 4 开发记录覆盖这些用例，代表 ID 包括 mamba2-1p3b-bfloat16、mamba2-1p3b-flat-float32、mamba2-2p7b-float16。
- 本地开发测量使用 msopprof Task Duration 最小值（或 DeltaNetChunkBwdOp 的整算子 Event 最小值，详见 experience.md），用于版本筛选；**尚未按新仓官方 3/15/1GiB ProfilerTimer 协议复测**，因此当前提交为 S1，不填写或复用旧路线的 environment/results。

## 已知限制

递推沿 chunk 串行，NC 较大时仍受串行链限制；U>=16 过度展开或跨 head 合并会触发寄存器/布局回退，2D/1D HEAD_BLOCK 方案实测变慢。flat 路径不启用 8-chunk 批量而是保持大 BLOCK；本地共享卡噪声大，最终需官方 runner 复核。当前未与现有 AscendNPU-IR 63.449% MBU 在新协议下对照。
