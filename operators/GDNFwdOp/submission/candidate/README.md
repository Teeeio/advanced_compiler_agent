# GDNFwdOp · OpenTileIR 候选

实现路线：OpenTileIR（Triton Python DSL，经 OpenTileConverter/OpenTileAS 编译到 Ascend950PR_9579）。

## 文件

- `GDNFwdOp.py`：Triton kernel 与算子入口。
- `opentile_runner.py`：官方 TileOPs runner 的 OpenTileIR `factory(op_name, case)` 适配。

## 使用方式

将本目录加入 `PYTHONPATH`，通过 `opentile_runner.factory` 注册 `opentile` 实现，再运行官方 manifest 用例。验证使用官方 TileOPs 输入种子、参考实现和全输出比较；不得复用旧 AscendNPU-IR 路线的成绩。

## 当前覆盖

OpenTileIR/Triton 迁移实现；官方 decode 26/278 例 Verify 全输出 PASS，另有 8 个代表 prefill/varlen 用例通过 CPU 替代参考但未计为官方 Verify PASS。本地开发口径 34 例平均 MBU 31.485%、MFU 0.256%，尚未按仓库 3/15/1GiB 协议采集。

当前为 S2（correctness）提交，尚未按仓库 3 预热 / 15 采样 / 1 GiB flush 性能协议采集；复测前不得将本地开发口径结果当作仓库性能成绩。
