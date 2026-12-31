# NSAVarlenFwdOp · OpenTileIR 候选

实现路线：OpenTileIR（Triton Python DSL，经 OpenTileConverter/OpenTileAS 编译到 Ascend950PR_9579）。

## 文件

- `NSAVarlenFwdOp.py`：Triton kernel 与算子入口。
- `opentile_runner.py`：官方 TileOPs runner 的 OpenTileIR `factory(op_name, case)` 适配。

## 使用方式

将本目录加入 `PYTHONPATH`，通过 `opentile_runner.factory` 注册 `opentile` 实现，再运行官方 manifest 用例。验证使用官方 TileOPs 输入种子、参考实现和全输出比较；不得复用旧 AscendNPU-IR 路线的成绩。

## 当前覆盖

OpenTileIR/Triton 当前实现，官方 4/4 verify 全输出 PASS（本提交为 S2 正确性证据）；本地开发口径平均 MBU 0.931%、MFU 0.242%，尚未按仓库 3/15/1GiB 协议采集，不宣称达标。

当前为 S2（correctness）提交，尚未按仓库 3 预热 / 15 采样 / 1 GiB flush 性能协议采集；复测前不得将本地开发口径结果当作仓库性能成绩。本算子负责人为 guoyihua；本提交按负责人安排覆盖原 fanfangfei 的 OpenTileIR 快照，旧版本可从 Git 历史追溯。
